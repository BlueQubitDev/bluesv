# 5. AVX2 for the CPU engine: a second build chosen at import, not a replacement for AVX-512

- **Date:** 2026-09-14
- **Status:** Proposed. Becomes Accepted when the two-instance build lands
  and the acceptance gate in the Decision (§5) has run on an AMD box.
- **Follows:** [0004](0004-remove-numba-cpu-kernels.md) (which left the
  "no AVX-512, no `bluesv.cpu`" hole and named this record as the one to
  fill it),
  the native-kernels plan
  (the kernel this record widens)
- **Supersedes:** nothing. Amends the "Bad" consequence of 0004 ("a machine
  without AVX-512 cannot run `bluesv.cpu` at all until an AVX2 build
  exists") and closes its last pending todo.
- **Cross-references:** [0002](0002-cirq-gate-fusion.md) (the fusion cap of
  4 is what makes the production path compute-bound, see Context),
  `benchmarks/spike_cpu_avx2/` (the port, the checks, the benchmark scripts
  and every number quoted here), `benchmarks/spike_cpu_avx512/` (the
  original width spike), `docs/RESULTS_randcirc_mem_native_cpu.md`.

## Context

### The ask

The team's target machines are AMD. The question put to this record was
whether to change `bluesv/cpu/native/kernels.cpp` from AVX-512 to AVX2,
on the reasoning that the regime that matters, above ~28 qubits where one
complex64 state vector is 2 GiB or more, is memory-bandwidth bound, so the
vector width should not matter and AVX2 would run on every AMD part.

Two things needed checking before acting on that: whether "AMD" actually
means "no AVX-512", and whether the production path really is
bandwidth-bound above 28 qubits. The first is a matter of record; the
second was measured, and turned out to be false for the path that
matters.

### What the engine is today

`bluesv.cpu._native` is one C++ translation unit built with
`-mavx512f -mavx512vl -mavx512dq -mavx512bw -mfma`. It exports
`apply_matrix` for k = 1..4 targets and `apply_run` (a record list applied
per 2^block_bits chunk, the path the fused low-target records take). The
SIMD footprint is small: 26 `_mm512_*` call sites inside two trait structs
(`F32`, `F64`) that fix the lane layout, the in-register "low bits"
(`LB` = 3 for complex64, 2 for complex128, mirrored by
`_NATIVE_LOW_BITS` in `engine.py`), a lane permutation, an odd-lane blend,
a masked store, and the FMA pair. `engine.py` refuses to import when
`has_avx512()` is false; there is no fallback since 0004.

### AMD and AVX-512: it depends on the generation

- Zen 2 (EPYC Rome, Ryzen 3000) and Zen 3 (EPYC Milan, Ryzen 5000) have no
  AVX-512. Today's build cannot import there.
- Zen 4 (EPYC Genoa/Bergamo, Ryzen 7000) has AVX-512 F, CD, VL, DQ, BW,
  VBMI, VNNI, BF16 and more, so every subset the build asks for. It
  executes 512-bit ops on a 256-bit datapath ("double-pumped"): peak FMA
  throughput is the same as AVX2, there is no frequency penalty, and the
  AVX-512 gains come from fewer instructions, 32 registers and masking
  rather than from width.
- Zen 5 server (EPYC Turin, Ryzen 9000 desktop) has a native 512-bit
  datapath, two 512-bit FMA units, and behaves like a modern Intel core
  in this respect. Zen 5 mobile (Strix Point) stays 256-bit.
- Cloud VM families mix these generations, sometimes under one SKU name,
  so an "AMD box" may or may not have AVX-512. The machine this record was
  written on is an Intel Xeon Platinum 8573C, so the AMD measurement
  (Decision §5) has to happen elsewhere.

qsim, the reference we benchmark against, ships four kernels
(`qsim_avx512`, `qsim_avx2`, `qsim_sse`, `qsim_basic`) and picks the
highest one the CPU supports with a raw CPUID probe at import. It does
not pick AVX2 on an AVX-512 machine. Qulacs is AVX2 only.

### Is the >28-qubit regime bandwidth-bound? Only for unfused gates

Measured on the Xeon 8573C session (10 physical cores, 20 threads, 260
MiB L3, 157 GB RAM), with the sources and JSON in
`benchmarks/spike_cpu_avx2/`:

- The in-place DRAM ceiling on this box is about 123 to 142 GB/s by
  median, up to about 145 best-of, counting read plus write bytes (a
  pthread STREAM probe, `stream.cpp`), 26 GB/s on one thread, saturating
  at 10 threads.
- The AVX-512 build's single-target and two-target passes reach that
  ceiling from n = 26 upward (140 to 160 GB/s effective for complex64,
  similar for complex128) and their thread scaling has the same shape as
  STREAM. For those kernels the premise is right: the width is irrelevant
  above 28 qubits.
- The four-target kernel with mixed targets runs at about 125 GB/s, which
  is also about 1000 GFLOP/s, and per-core it is at 117 GFLOP/s, roughly
  80% of the AVX-512 FMA peak. It sits on the DRAM ceiling and the compute
  ceiling at the same time. The four-target kernel with all targets high
  reaches 70 to 87 GB/s and is limited by neither (a per-core access
  pattern issue, out of scope here).
- `apply_run`, the blocked fused path, reaches only 37 to 47 GB/s and 600
  to 760 GFLOP/s at 20 threads with linear thread scaling to 10 cores. It
  is compute-bound outright.

The mechanism is arithmetic intensity. A dense k-target gate does 2^k
complex multiply-adds per amplitude, so with 16 bytes of traffic per
complex64 amplitude (read and write) it does 1 flop per byte at k = 1, 2
at k = 2, 4 at k = 3 and 8 at k = 4. At a 140 GB/s ceiling a k = 4 pass
needs about 1100 GFLOP/s to be bandwidth-bound. The 10-core AVX-512 peak
here is about 1170 GFLOP/s, so k = 4 lands exactly at the balance point.
The AVX2 peak on a core with 512-bit FMA units is half that, about 730
GFLOP/s, so a k = 4 pass on AVX2 can use at most about 90 GB/s and is
compute-bound. Fusion ([0002](0002-cirq-gate-fusion.md), cap 4) exists
precisely to raise the intensity: after fusion the n = 28, d = 20 random
circuit is 72 records of which 65 are k = 4. The production path is
therefore almost entirely the one kernel class that is not
bandwidth-bound, at every size. The >28-qubit premise holds for the
single- and two-target gates that the production path hardly ever runs.

### The AVX2 port and what it measured

`benchmarks/spike_cpu_avx2/kernels_avx2.cpp` is a 233-line `diff -u`
away from `kernels.cpp` (46 lines removed, 107 added, most of them the
mapping comment and two small helpers per trait). Only the trait structs
change: `__m512` to `__m256`, LB 3/2 to 2/1, `_mm512_mask_storeu` to
`_mm256_maskstore` with a sign-bit lane mask, `_mm512_permutexvar_ps` to
`_mm256_permutevar8x32_ps` (the double variant goes through the float
view since AVX2 has no variable cross-lane `pd` permute),
`_mm512_mask_blend` to an immediate `_mm256_blend`,
`_mm512_broadcast_f64x2` to `_mm256_broadcast_pd`. The plan, the
threading, the blocking and `apply_run` are untouched. The build contains
no `zmm` instruction (checked in the assembly). `has_avx2()` is added;
`has_avx512()` still reports the CPU. Correctness: 6119 `apply_matrix`
cases across both dtypes, n = 3..14, every k = 1..4 target tuple class and
control placement agree with the reference to 9.4e-8 (complex64) and
1.8e-16 (complex128); 372 `apply_run` cases likewise; with the AVX2
module injected as `bluesv.cpu._native`, `test_cpu_native.py` passes 199
and skips 214 (the same layout-fit skips as 0004), and the `cpusim`,
`apply_matrix` and `fusion` suites pass 266 with zero failures.

Performance on the same box, same protocol, 20 threads, geometric mean
over n = 28, 29, 30 of the AVX2 time divided by the AVX-512 time:

- k = 1, k = 2 and controlled passes: 0.95 to 1.04 for both dtypes. Both
  builds sit on the DRAM ceiling; the premise holds here.
- k = 4 mixed targets: 2.08 (complex64), 1.98 (complex128); achieved
  bandwidth drops from about 125 to about 60 GB/s.
- k = 4 all-high: 2.12 and 1.98.
- `apply_run`: 1.47 and 1.56.
- The ratios do not depend on thread count: at n = 30 the k = 4 ratio is
  2.38 on one thread and 2.08 on twenty, `apply_run` about 1.5
  throughout. The single-thread AVX2 k = 4 kernel runs at 49 GFLOP/s with
  HB = 8 and 70 GFLOP/s with HB = 4, that is 96% of the AVX2 FMA peak,
  while touching only 6 GB/s of the 26 GB/s single-thread DRAM limit. It
  is FMA-bound, not memory-bound, at 30 qubits.
- Register pressure matters. The kernel accumulates HB = 8 output blocks,
  which fits in 32 zmm registers and spills in 16 ymm registers. Rebuilt
  with `-DBLUESV_HB_MAX=4` the k = 4 mixed ratio improves from 2.08 to
  1.40 (about 89 GB/s, the AVX2 FMA peak across 10 cores); it does not
  help the all-high or `apply_run` cases.

End to end, through the real production path (`build_random_circuit`,
`fuse` at cap 4, `CpuStateVec.apply_records`; script `e2e_circuit.py`,
median of three), the AVX2 build with HB = 8 takes 1.94x the AVX-512 wall
time at n = 24, d = 20; 2.14x at n = 28, d = 20; 2.01x at n = 30, d = 10;
and 2.05x at n = 28, d = 20 in complex128. With HB = 4 those become
1.51x, 1.64x, 1.58x and 1.56x. The three builds agree on the final state
to 2e-9 (complex64) and 3e-18 (complex128) at n = 22. The penalty does
not shrink with n; the figure below shows why, the fused path never
reaches the DRAM ceiling on AVX2.

![AVX2 vs AVX-512 on the Xeon 8573C](figures/0005-avx2-vs-avx512.png)

### What the Intel measurement does and does not say about AMD

The 2x FMA peak gap between AVX2 and AVX-512 is a property of cores with
512-bit FMA units: this Xeon, and Zen 5 server. On Zen 4 the two peaks
are equal, so the flop-count half of the penalty disappears there and
what remains is the register-file half (the HB = 8 versus HB = 4
experiment shows that alone is worth 1.4x to 2.1x on this kernel), the
masked stores, and the instruction count. The Zen 4 penalty for an AVX2
build is therefore expected to be well under the 1.5x to 1.6x measured
here with HB = 4, but it has not been measured, and on a Zen 5 server the
Intel numbers should carry over. On Zen 2/3 there is no comparison to
make: AVX2 is the only build that runs.

### Against qsim at equal width: the fairer comparison

The ratios above are bluesv against itself. The comparison the rest of
the repository makes is against qsim, and qsim ships an AVX2 kernel of
its own, so the fair question is how bluesv's AVX2 build stands against
qsim's AVX2 kernel and bluesv's AVX-512 build against qsim's AVX-512
kernel, on the same circuit and protocol. qsim's kernel is chosen at
package import by a CPUID probe (`qsim_decide.detect_instructions`), and
two kernels cannot coexist in one process (pybind11 refuses to register
`Circuit` twice), so `e2e_qsim.py` stubs the probe before the import and
runs one kernel per process, asserting `qsimcirq.qsim.__name__` each
time. Same box, same day, same `build_random_circuit`, 20 threads,
complex64 (qsim's CPU kernels are float32 only), median of three, at
n = 24, 26, 28 with d = 20 and n = 30 with d = 10. qsim was run at its
default fusion cap of 2 and at cap 4, the setting
`benchmarks/randcirc_mem_cpu.py` already uses; cap 4 is the relevant
baseline, since cap 2 costs qsim about 2x on AVX-512 and 1.6x on AVX2
above n = 26. The bluesv builds were rerun the same day rather than
reusing the rows above; the 1.5x (HB = 4) and 1.9x (HB = 8) AVX2
penalties reproduce.

![bluesv vs qsim at equal ISA width](figures/0005-avx2-vs-qsim.png)

Geometric means over the four points, wall time relative to qsim at the
same width and cap 4:

- AVX-512 against AVX-512: bluesv takes 0.68 of qsim's time (0.64 to
  0.73 per point), in line with the 1.45x to 1.55x advantage recorded in
  `docs/RESULTS_randcirc_mem_native_cpu.md` on the 8370C.
- AVX2 against AVX2: bluesv with HB = 4 takes 0.80 of qsim's time (0.74
  to 0.91, the margin narrowing with n); with HB = 8 it is at parity,
  0.99 (0.93 to 1.09, behind qsim at n = 28 and 30). Against qsim's
  default cap 2 the HB = 4 build takes 0.49.
- qsim's own width penalty is smaller than bluesv's: its AVX2 kernel
  takes 1.29x its AVX-512 kernel at cap 4 (1.40 at n = 24 falling to
  1.21 at n = 30), and only 1.04x at cap 2, where its passes are
  two-target and bandwidth-bound. bluesv's penalty at the same cap 4 is
  1.51x with HB = 4 and 1.87x with HB = 8.

Correctness of the comparison: at n = 22, d = 20 the qsim AVX2 and
AVX-512 states agree to 2.4e-9, the three bluesv builds to 2.0e-9, and
every qsim/bluesv pair to 3.6e-9 once qsim's state is bit-reversed
(qsim indexes amplitudes in the opposite qubit order from bluesv and
cirq's `final_state_vector`); no global phase is needed.

What this changes in the reading of the record: the AVX2 build is not
merely "1.5x slower than our AVX-512 build", it is still faster than
qsim's AVX2 kernel on the same machine, by a margin that is smaller than
the AVX-512 margin because qsim loses less from narrowing than bluesv
does. That difference is the register-pressure and FMA-bound behaviour
of the k = 4 kernel described above, and it is the measurable gap an
AVX2 kernel tuning pass would close (qsim's cap-4 AVX2 kernel reaches
1.29x of its AVX-512 time, so roughly 1.3x is the target, not 1.0x). It
also bears on Decision §6: qsim at cap 2 is 1.64x slower than at cap 4
on AVX2, so lowering the fusion cap on the AVX2 instance would have to
beat that headwind, which makes a net gain from a cap of 3 unlikely but
does not rule it out.

## Decision

1. **Do not replace AVX-512 with AVX2.** The AVX-512 kernel stays the
   preferred engine on every CPU that reports it, including AMD Zen 4 and
   Zen 5. Switching the only build to AVX2 would cost 1.5x to 2x on every
   Intel and Zen 5 box and an unmeasured but non-zero amount on Zen 4,
   in exchange for running on Zen 2/3.
2. **Add an AVX2+FMA instance of the same kernel and choose one at
   import.** One source, `kernels.cpp`, with the width confined to the
   trait structs as the port already does; the translation unit is
   compiled twice (`-mavx512f -mavx512vl -mavx512dq -mavx512bw -mfma` and
   `-mavx2 -mfma`) into two namespaces or two objects linked into the one
   `_native` extension, and `engine.py` (or the module init) picks the
   AVX-512 instance when `has_avx512()` is true and the AVX2 instance when
   only `has_avx2()` is. This is qsim's pattern minus the separate `.so`
   files. Function multiversioning (`target_clones`,
   `__builtin_cpu_supports`) is ruled out: it does not clone
   width-specific intrinsics, and the zig-backed clang 21 on the volume
   cannot link `__cpu_model` (already noted at `kernels.cpp:481`).
3. **The AVX2 instance is built with `BLUESV_HB_MAX=4`.** The AVX-512
   instance keeps HB = 8. The `LOW_BITS` of the chosen instance are
   exported as module attributes and `engine.py` reads them instead of
   hardcoding `_NATIVE_LOW_BITS`; the chunk floor in `apply_run` follows.
4. **An override for testing:** `BLUESV_CPU_ISA=avx2` forces the AVX2
   instance on an AVX-512 machine so the test suite and the benchmarks
   can exercise it without an AMD box. The import error message in
   `engine.py` changes from "needs AVX-512" to "needs AVX2 with FMA".
5. **Acceptance gate, to be run before this record flips to Accepted:**
   `bluesv/tests/test_cpu_native.py` and the `cpu` suite pass with the
   override set (199 passed, 214 skipped is the current number); the
   memory ruler stays within 1.05 of one state vector; and the end-to-end
   script in the spike is run once on a Zen 3 box (to show the AVX2
   instance is what imports and runs there) and once on a Zen 4 box (to
   record the AVX-512 versus AVX2 gap on a 256-bit datapath, which this
   record could not measure). Those two numbers go in the Changelog.
6. **Left open, for the implementation to measure, not decided
   here:** a per-instance fusion cap. At k = 3 the intensity is 4 flops
   per byte, which at 140 GB/s needs about 560 GFLOP/s, under the AVX2
   peak on this box. So capping fusion at 3 on the AVX2 instance would
   make the fused path bandwidth-bound again, at the price of roughly
   4/3 as many passes over memory. Whether that nets out positive on
   AVX2, and whether it matters at all on Zen 4, is a one-afternoon
   measurement with the spike's scripts.

## Consequences

- Good: `bluesv.cpu` imports on every x86-64 part with AVX2 and FMA,
  which closes the hole 0004 opened, without giving anything up on the
  machines that have AVX-512.
- Good: the width lives in one place, the trait structs, and the AVX2
  port already exists and is verified; the implementing change is
  plumbing (two compilations, dispatch, the `LOW_BITS` attribute, the
  override), not kernel work.
- Good: the benchmark protocol (`bench_native.py`, `compare.py`,
  `e2e_circuit.py`) now takes a module path, so any future kernel
  variant gets the same roofline and end-to-end numbers for free.
- Bad: the build takes about twice as long and the extension roughly
  doubles in size; the wheel from `build_wheel.sh` must contain both
  instances.
- Bad: two code paths to keep correct. Mitigated by the override in
  Decision §4: CI can run the suite twice on one AVX-512 box.
- Bad: on Zen 2/3 the engine will be 1.5x to 2x slower than it is on an
  AVX-512 core of the same generation, and that is not a bug to file
  against the kernel. The fused path is compute-bound there. It still beats qsim's AVX2 kernel on the same
  core (0.80 of its time with HB = 4 on the Intel box), but by less
  than the AVX-512 build beats qsim's AVX-512 kernel (0.68).
- Neutral: the "memory-bound above 28 qubits" intuition is correct for
  single- and two-target gates and should keep guiding the GPU work,
  where it was formed. On the CPU it stops being true the moment fusion
  raises the intensity to k = 4, and the fusion cap and the vector width
  have to be reasoned about together.

### Pending todos

- [x] Implementation: two-instance build of `kernels.cpp`,
      dispatch at import, `LOW_BITS` exported, `BLUESV_CPU_ISA` override,
      `build.sh`, `CMakeLists.txt` and `build_wheel.sh` updated, the README
      and `engine.py` messages reworded (Decision §2 to §4). Landed
      2026-09-15 in the working tree; see the Changelog entry of that date.
- [ ] Run the acceptance gate (Decision §5) including the Zen 3 and Zen 4
      end-to-end numbers; record them in the Changelog; flip Status to
      Accepted; tick the 0004 todo that points here.
- [ ] Measure the per-instance fusion cap (Decision §6) and either fold
      the result into this record's Changelog or open a record for it.

## Evidence and artifacts

- `benchmarks/spike_cpu_avx2/kernels_avx2.cpp` and `kernels_avx2.diff`,
  the port; `port.py`, the scripted transformation that produced it;
  `check_avx2.py` and `run_tests_avx2.py`, the correctness runs and
  their logs under `data/pytest_*.log`.
- `benchmarks/spike_cpu_avx2/stream.cpp` and `data/stream_results.txt`,
  the DRAM ceiling; `bench_native.py` and `data/bench_*.json`, the
  per-kernel sweeps and thread scalings for the AVX-512, AVX2 and AVX2
  HB = 4 builds; `compare.py` and `data/compare.txt`, every ratio quoted
  above; `e2e_circuit.py` and `data/e2e_results.jsonl`, the end-to-end
  runs; `run_all_avx2.sh`, the driver; `plot_0005.py`, the figure.
- `benchmarks/spike_cpu_avx2/e2e_qsim.py` (qsim runner with the forced
  kernel), `run_qsim_cmp.sh` (builds the two AVX2 modules and runs the
  whole matrix), `compare_qsim.py` and `data/compare_qsim.txt` (the
  equal-width ratios), `plot_0005_qsim.py` (the second figure);
  `data/e2e_qsim.jsonl` (16 qsim rows) and `data/e2e_results_qsimcmp.jsonl`
  (the same-day bluesv rerun, 12 rows).
- `bluesv/cpu/engine.py` lines 41 to 67, the import gate this record
  widened (the build hint, the `_native` import with the override
  rejection passed through, the `ISA is None` check and the public
  `ISA`); `bluesv/cpu/native/common.cpp` lines 84 to 108, the CPUID
  probes `has_avx512` / `has_avx2` and the note about `__cpu_model` (they
  moved out of `kernels.cpp` when it became the parametric source).

## Changelog

- 2026-09-14 — record written (Proposed). Port,
  correctness checks, roofline and end-to-end measurements done on the
  Intel Xeon 8573C machine; nothing in `bluesv/cpu` changed. AMD
  measurements outstanding.
- 2026-09-14 — added the equal-width comparison against qsim 0.17.0
  (AVX2 vs `qsim_avx2`, AVX-512 vs `qsim_avx512`, both at qsim fusion
  cap 2 and 4) on the same Xeon 8573C session; second figure and the
  `e2e_qsim.py` / `run_qsim_cmp.sh` scripts added to the spike. No change
  to the Decision.
- 2026-09-15 — the implementation landed (first pending todo ticked;
  Status stays Proposed because the AMD runs of Decision §5 have not
  happened). What landed, in `bluesv/cpu/native/`: `common.hpp` /
  `common.cpp` hold what both instances share, the thread pool and the two
  CPUID probes; `kernels.cpp` is now a parametric source that refuses to
  compile on its own and is included by two one-screen wrapper translation
  units, `kernels_avx512.cpp` (defines `BLUESV_ISA_AVX512 1`, namespace
  `bluesv_avx512`, HB_MAX 8, built with the AVX-512 flags) and
  `kernels_avx2.cpp` (`BLUESV_ISA_AVX512 0`, `bluesv_avx2`, HB_MAX 4,
  built with `-mavx2 -mfma`); `module.cpp` is the pybind11 entry point that
  registers each instance as a submodule and does the choosing. The module
  contract: `bluesv.cpu._native.avx512` and `.avx2` each export
  `apply_matrix`, `apply_run`, `LOW_BITS_C64`, `LOW_BITS_C128`, `HB_MAX`
  and `ISA` (3 / 2 / 8 / `"avx512"` and 2 / 1 / 4 / `"avx2"`); the top
  level exports `has_avx512()`, `has_avx2()`, `num_threads()`,
  `set_num_threads()`, `ISA` (the chosen instance's name, or `None` when
  the CPU has neither), `instance` (the chosen submodule) and aliases of
  the chosen instance's kernels and constants, so existing callers of
  `_native.apply_matrix` are unchanged. The choice: `BLUESV_CPU_ISA` unset
  or empty gives AVX-512 when the CPU reports it and AVX2 otherwise;
  `avx512` or `avx2` in any case forces that instance (an `ImportError`
  from the extension if the CPU lacks it); any other value is an
  `ImportError` naming the variable, which `engine.py` now passes through
  with a plain `bluesv.cpu:` prefix instead of wrapping it as "extension
  not built". `engine.py` reads `_NATIVE_LOW_BITS` from the module,
  refuses to import when `ISA` is `None` with the "lacks AVX2 with FMA"
  wording, and exposes `bluesv.cpu.engine.ISA`. `build.sh`,
  `CMakeLists.txt` and `build_wheel.sh` compile the two wrapper TUs with
  per-source flags into the one extension; the `build.sh` path is what
  produced the tested binary, the CMake path is written but unverified
  because neither cmake nor ninja is installed on this offline session.
  Checks at implementation: the new AVX-512 instance was compared
  against the previous single-instance build over 780 `apply_matrix` /
  `apply_run` cases and produced byte-identical output (0 mismatches),
  and the AVX2 object contains zero `zmm` or mask-register (`k0`..`k7`)
  instructions; re-checked here by compiling `kernels_avx2.cpp` to
  assembly with `build.sh`'s exact flags (`-O3 -mavx2 -mfma`): 0 `zmm`
  and 0 mask-register lines in 33569 instruction lines, against 8958 and
  490 in the AVX-512 TU compiled the same way (no `objdump` or `nm` is
  installed on this session, so the shipped `.so` itself was not
  disassembled). Acceptance gate
  (Decision §5) on this Intel Xeon 8573C session, 20 threads, once
  unforced (AVX-512 chosen) and once with `BLUESV_CPU_ISA=avx2`:
  `test_cpu_native.py` alone passes 199 and skips 214 under either
  instance, the same counts §5 quotes for the spike module; together with
  the new `test_cpu_native_isa.py` (22 passes and one skip, the
  forced-or-not test that does not apply to the current mode) the pair
  passes 221 and skips 215 under either; `test_cpusim.py`, `test_apply_matrix.py` and
  `test_fusion.py` pass 266 and skip 435 under either, matching the 266
  in Context; the wider `-k "cpu or cpusim or apply_matrix or fusion"`
  selection over `bluesv/tests` passes 1073 and skips 657 under either.
  The memory ruler (`benchmarks/randcirc_mem_cpu.py`, `bluesv-cpu`,
  complex64, depth 10) reports a peak RSS of 1.018 state vectors at
  n = 26 and 1.002 at n = 28 for both instances, inside the 1.05 gate.
  End to end through `e2e_circuit.py` pointed at the production `.so`
  under the override (n = 28, d = 20, complex64, median of three): 2.80 s
  on the AVX-512 instance, 4.41 s on the AVX2 instance, a ratio of 1.58,
  which reproduces the HB = 4 penalty of 1.51x to 1.64x measured with the
  spike modules; the two final states agree in norm and in the checksum
  the script prints. Still open: the Zen 3 and Zen 4 end-to-end runs of
  §5 (no AMD session type exists here) and the §6 fusion-cap measurement;
  the record flips to Accepted when the first of those is done.
- 2026-09-15 — the 0.0.2 portable wheel died with SIGILL on an AVX2-only
  EPYC 7763 (Zen 3) at the first numpy array access, before any kernel ran.
  The illegal instruction was not in a kernel: at file offset 0x3730b of the
  shipped `_native*.so`, pybind11's `npy_api::lookup()` loads the numpy
  function table right after its `PyArray_RUNTIME_VERSION_ < 7` check with
  `kxnorw k1,k0,k0`, `vpgatherdq zmm2{k2}` and `vmovdqu64`. The mechanism:
  `kernels.cpp` included the pybind11 headers, so every pybind11 inline and
  template function it used was instantiated in both kernel TUs as a weak
  COMDAT symbol, and the linker keeps one copy per symbol for the whole
  module, here the `-mavx512f` one (the pre-fix `kernels_avx512.o` had 258
  weak symbols, 202 of them `pybind11::*`, with 70 AVX-512 instructions in
  ten of them: `npy_api::lookup()`, `instance::allocate_layout()`,
  `get_internals()`, `cpp_function::dispatcher`, ...). Per-TU flags cannot
  protect a body that two TUs emit, and the CMake build's LTO merged the same
  COMDATs at the IR level. The fix moves the pybind11 boundary out of the
  kernel TUs: `kernels.hpp` defines a plain `KernelRecord` and a
  `KernelInstance` table of function pointers plus constants; `kernels.cpp`
  includes no pybind11 header and no std container (fixed-size plans, a
  function-pointer `parallel_for`), so `kernels_avx512.o` now has zero weak
  symbols and its only undefined references are `num_threads`,
  `parallel_for`, `std::logic_error`, aligned new/delete, the unwinder and
  `memcpy`; `module.cpp`, compiled for baseline x86-64, owns every pybind11
  template (argument checking, numpy access, the GIL, the dispatch into
  `bluesv_avx512::instance()` / `bluesv_avx2::instance()`). The Python
  surface of `_native` is unchanged; `check.py` and the suites pass on both
  instances (221/215 and 1073/657 as before). With it: the CMake target is
  built `NO_EXTRAS` (no LTO, no post-build strip) with `install.strip =
  false`; debug info is dropped by `bluesv/cpu/native/strip_debug.py` after
  linking instead of `-Wl,--strip-debug`, which zig's `c++` turns into a full
  strip, so the shipped `.so` keeps its `.symtab` (640 KB against 535 KB
  fully stripped, 156 KB of it names, while `.text` shrank from 379 to 331
  KB); and `build.sh` passes the wheel's `-target x86_64-linux-gnu.2.28`,
  since without a target zig builds its static libc++ for the native CPU and
  the in-tree `.so` carried zmm code in `std::__introsort` and friends. Two
  checks now guard this: `bluesv/tools/check_isa_leak.py`, run by
  `build_wheel.sh` on every wheel, fails if any `%zmm`, `%k0-7`, EVEX-only or
  `%xmm16-31` instruction sits in a function whose mangled name lacks
  `avx512` (fixed wheel: 3503 AVX-512 instructions, all inside, 0 outside;
  the 0.0.2 wheel had 3749 unattributable, the old in-tree build 1841
  outside); and a CI import-plus-`apply_matrix` smoke on a GitHub-hosted
  Milan runner (`bluesv/tools/smoke_cpu.py`), both added alongside this change.
