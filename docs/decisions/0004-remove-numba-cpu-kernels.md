# 4. Remove the Numba CPU kernels; the C++ AVX-512 extension is the only CPU statevector engine

- **Date:** 2026-09-10
- **Status:** Accepted 2026-09-11. Acceptance gate run with `numba` made
  unimportable (a `sitecustomize` setting `sys.modules["numba"] = None`;
  numba sits in the read-only base venv, so it cannot be removed from an
  environment): `bluesv/tests/test_cpu_native.py` 199 passed, 214 skipped
  (the skips are control-layout parametrizations that do not fit, not
  numba-related; the "184" of the native-kernels plan §9 predates the N2 additions);
  `bluesv/tests -k cpu` 1048 passed, 223 skipped; the memory ruler
  (`benchmarks/randcirc_mem_cpu.py`, n=24, d=10, complex64) reports peak
  0.130 GiB against a 0.125 GiB one-state-vector theory, ratio 1.038.
- **Follows:** [0003](0003-cpu-numba-avx.md) (the plan that created the code
  this record removes),
  the native-kernels plan
  (the C++ engine this record makes the sole engine)
- **Supersedes:** the native-kernels plan §3, the clause "`kernels.py` Numba kernels stay
  as the no-toolchain fallback", and §8, "non-AVX-512 boxes take the Numba
  path". [0003](0003-cpu-numba-avx.md) is superseded as a whole: its goal (one state
  vector, within ~2.5x of qsim-cpu) is met by the C++ engine, not by the Numba
  one.
- **Cross-references:** `docs/RESULTS_randcirc_mem_cpu.md` (2026-09-01, the Numba
  edition of the sweep: ~2.8x slower than qsim-cpu, judged structural),
  `docs/RESULTS_randcirc_mem_native_cpu.md` (2026-09-04, the C++ edition: 0.63x of
  qsim-cpu at n=26–28, d=30)

## Context

`bluesv.cpu` has carried two implementations of the same hot path since N1
of the native-kernels plan landed (2026-09-04):

- **Numba JIT kernels**, `bluesv/cpu/kernels.py` (252 lines), from
  [0003](0003-cpu-numba-avx.md) (2026-09-01). They gave bluesv its first one-state-
  vector CPU engine and settled at ~2.8x slower than qsim-cpu; the CPU4 tuning
  pass in `docs/RESULTS_randcirc_mem_cpu.md` concluded the remaining gap is
  structural for LLVM-auto-vectorized loops (no in-register shuffles, no
  control over the accumulator layout).
- **C++ AVX-512 intrinsics**, `bluesv/cpu/native/kernels.cpp` (506 lines) plus
  `schedule.py`, built by `pip install .` (scikit-build-core)
  or `bluesv/cpu/native/build.sh`. After N2 blocking it runs the random-circuit sweep at 0.63x of qsim-cpu with a
  peak-RSS ratio of 1.002–1.010, and its k=4 kernel sits on the DRAM floor.

`engine.py` dispatches between them at import time (`_load_native()`,
`NATIVE`, kill switch `BLUESV_CPU_NATIVE=0`). The Numba path is taken for:

1. machines without the built extension;
2. machines whose CPU lacks AVX-512 (`_native.has_avx512()` false); the AVX2
   object that the native-kernels plan §3 planned as `dispatch.cpp` was never built
   (§8: "Not done in N1");
3. shapes the extension does not cover: k = 5 and 6 targets
   (`_K_MAX_FAST = 6`, native handles k ≤ 4) and state vectors with fewer
   than 3 index bits;
4. `initialize_state_vector`, via `kernels.fill`;
5. the six kernel functions re-exported from `bluesv/cpu/__init__.py`.

The cost of keeping both:

- Every kernel change has to be proven twice, and the differential suite
  only proves the path the test machine takes. `test_cpu_native.py` and
  `test_cpusim.py` both `importorskip("numba")`, so a numba-free environment
  silently skips the C++ tests too.
- `numba>=0.59` is a hard dependency of the `cpu` and `test` extras in
  `pyproject.toml` even though the production path no longer uses it, and
  numba's JIT warm-up has to be excluded from every benchmark by hand
  (`benchmarks/randcirc_mem_cpu.py` lines 222–238).
- The fallback masks build problems: a broken or missing extension degrades
  to a 2.8x-slower engine instead of failing, so a sweep can silently
  measure the wrong code.
- Two engines is the wrong shape for a repo whose stated purpose is a
  from-scratch cuStateVec: the GPU side has one CUDA implementation per
  kernel, not a CuPy fallback.

## Decision

**Delete the Numba engine. `bluesv.cpu` is the C++ extension, or it is not
importable.**

1. Remove `bluesv/cpu/kernels.py` and the six kernel re-exports from
   `bluesv/cpu/__init__.py`; drop `numba` from the `cpu` and `test` extras
   in `pyproject.toml`.
2. `engine.py`: `_load_native()` becomes the import itself. If the extension
   is missing, or the CPU lacks AVX-512, `import bluesv.cpu` raises
   `ImportError` with a message naming `pip install .` and the AVX-512
   requirement. `BLUESV_CPU_NATIVE=0` goes away, since there is nothing to
   switch to.
3. Shapes the extension does not cover fall to `bluesv.ref`, which is
   already the fallback for k > 6: k = 5 and 6 targets (unreachable from the
   fusion path, whose cap is 4) and state vectors below 8 amplitudes.
   `initialize_state_vector` uses the extension's `fill` if present, else
   NumPy. Neither is a hot path.
4. Tests: replace `importorskip("numba")` in `test_cpu_native.py` and
   `test_cpusim.py` with a skip on `bluesv.cpu` not importable, so a
   numba-free environment runs the C++ suite rather than skipping it.
5. Benchmarks: `benchmarks/randcirc_mem_cpu.py` loses its numba warm-up
   shim. `benchmarks/plot_randcirc_mem_cpu_native.py` keeps reading the
   archived Numba sweep from `benchmarks/data/` as a historical series
   labeled "prev. edition"; nothing in it executes the removed code.
   `benchmarks/spike_cpu_avx512/bench2.py` (the Numba comparison arm of
   the spike) is deleted with the engine it compared against.
6. Docs: 0003's Status flips to `Superseded by 0004`; the native-kernels plan gets a
   dated note above §3; the `README.md`
   Installing section states that the CPU engine requires the built
   extension and an AVX-512 CPU. `RESULTS_*` files are history and are
   not edited.

Options considered and not taken:

- **Keep Numba as the non-AVX-512 fallback only** (the native-kernels plan §3
  design). Rejected: it keeps the double-proof cost and the silent-degrade
  failure mode for a case that no CPU machine used so far has hit (the
  Xeon 8573C and 8370C both have AVX-512, and so does the machine this
  record was written on).
- **Build the AVX2 object first, then remove Numba** (`dispatch.cpp` from
  the native-kernels plan §3). Deferred, not rejected: it is the right answer if a
  non-AVX-512 machine type ever matters, and it is a follow-up record, not
  a reason to keep a second engine in Python. The ImportError message is
  the placeholder.
- **Fall back to `bluesv.ref` everywhere the extension is absent.** Rejected
  for the missing-extension case: `ref` is ~100x slower than qsim-cpu and
  holds several state vectors, so a sweep against it would be a silent
  100x regression rather than a loud build failure. Accepted only for the
  cold shapes in item 3, where it already was the fallback.

## Consequences

- Good: one CPU engine, one proof. Every `cpu`-backend test exercises the
  C++ code, and a broken build fails at import instead of degrading.
- Good: `numba` leaves the dependency set. `bluesv.cpu` needs NumPy plus
  the built extension, matching how `bluesv.gpu` needs CuPy plus CUDA.
- Good: benchmarks lose the JIT warm-up special case; the measured region
  is the same code for every backend.
- Bad: a machine without AVX-512 cannot run `bluesv.cpu` at all until an
  AVX2 build exists. `bluesv.ref` and `bluesv.cpusim`'s ImportError message
  are what such a machine gets. This is a knowing narrowing of the
  the native-kernels plan §3 promise and is the trigger for the next CPU record.
  (Note, 2026-09-15: that AVX2 build landed under
  [0005](0005-cpu-avx2-second-build.md) as a second instance in the same
  extension, chosen at import; 0005 stays Proposed until its acceptance
  gate has run on AMD, so this consequence is closed in code but not yet
  in the record.)
- Bad: `pip install .` with a working C++17 toolchain (zig 0.16 on the
  volume, or a system clang/gcc) becomes mandatory for any CPU work; a
  fresh session that has not built the extension cannot fall through to a
  pure-Python engine.
- Neutral: the Numba sweep numbers in `docs/RESULTS_randcirc_mem_cpu.md` and the
  archived `benchmarks/data/` JSON remain valid history and are still
  plotted as the previous edition.

### Pending todos

- [x] Land items 1–6 of the Decision in one commit tagged `(ADR 0004)`
      (2026-09-11).
- [x] Run the acceptance gate in a numba-free environment and record the
      counts in the Status (2026-09-11; done by blocking the import, since
      numba lives in the read-only base venv).
- [x] Flip Status to Accepted; finalize 0003's `Superseded by 0004` and add
      the dated note to the native-kernels plan (2026-09-11).
- [x] Open ADR 0005 if and when an AVX2 build is needed (2026-09-14,
      [0005](0005-cpu-avx2-second-build.md), Proposed; the todo that
      closes this one is in that record).

## Evidence and artifacts

- `docs/RESULTS_randcirc_mem_cpu.md` §"The CPU4 tuning pass, and why ~2.8x is
  where Numba stops" — the structural argument against the Numba path.
- `docs/RESULTS_randcirc_mem_native_cpu.md` and
  `benchmarks/data/randcirc_mem_cpu_n2b.json` — the C++ engine at 0.63x of
  qsim-cpu, peak RSS 1.002–1.010 of one state vector.
- the native-kernels plan §8–§9 — N1/N2 test counts (test_cpu_native 180 + 4; cpu
  suite 1029 → 1048) and the list of what N1 did not do.
- `bluesv/cpu/engine.py` lines 40–59 (dispatch), 106–141 (per-record
  fallback), 302–313 (fill) — the code paths the Decision removes or
  reroutes.

## Changelog

- 2026-09-10 — record written (Proposed); nothing
  removed yet.
- 2026-09-11 — items 1–6 landed; `kernels.py` (252 lines) and the Numba
  branches of `engine.py` deleted, `numba` dropped from the `cpu` and
  `test` extras, `import bluesv.cpu` now raises `ImportError` without the
  extension or AVX-512. Gate passed numba-free; Status → Accepted. Not
  done in this commit: `build_wheel.sh`, `benchmarks/randcirc_mem_cpu.py`
  and `benchmarks/spike_cpu_avx512/` are untracked in the repo, so their
  edits (post-build check no longer calls `native_available()`; warm-up
  shim removed; `bench2.py` deleted) sit in the working tree until they
  are first committed. The `cpusim` comment in
  `bluesv/integration/backend_bluesv.py` is likewise left in the working
  tree because that file carries an unrelated uncommitted change.
