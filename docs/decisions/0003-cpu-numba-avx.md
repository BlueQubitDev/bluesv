# 3. A real CPU engine for bluesv — Numba JIT + AVX

> Moved verbatim from the repo root (`PLAN_cpu_numba_avx.md`) into the
> decision log on 2026-09-10; only this header block was added. Its own
> meta line below still reads "proposed" because the plan file was never
> edited after the engine landed.

- **Date:** 2026-09-01
- **Status:** **Superseded by [0004](0004-remove-numba-cpu-kernels.md)**
  as of 2026-09-11 — the Numba engine is removed and `bluesv.cpu` is the C++
  AVX-512 extension only. Was Accepted 2026-09-01 (CPU1–CPU4 landed;
  measured in `docs/RESULTS_randcirc_mem_cpu.md`, ~2.8x slower than qsim-cpu),
  then displaced as the hot path by the C++ engine
  (the native-kernels plan, 2026-09-04)
- **Follows:** [0001](0001-custatevec-from-scratch.md),
  [0002](0002-cirq-gate-fusion.md) (`bluesv.fusion` reused as-is)
- **Followed by:** the native-kernels plan
  (C++ engine, planned as a fallback-preserving addition),
  [0004](0004-remove-numba-cpu-kernels.md) (removal)

**Date:** 2026-09-01 · **Status:** proposed, spike-validated ·
**Motivated by:** `docs/RESULTS_randcirc_mem_cpu.md` (bluesv has no production CPU
path; the `bluesv.ref` stand-in is ~100x slower than qsim-cpu and peaks at ~7
state vectors of RAM).

## 0. Goal and non-goals

Give `bluesv` a CPU engine that

- holds **exactly one** state vector (memory ratio ~1.0 on the
  `benchmarks/randcirc_mem_cpu.py` ruler, like qsim-cpu and like our GPU
  engine), and
- closes most of the ~100x wall-clock gap to qsim-cpu (target: within ~2.5x
  at first landing, stretch within ~1.5x),

with **localized changes only**:

- nothing under `bluesv/gpu/`, `bluesv/multigpu.py`, or the CUDA source is
  touched;
- `bluesv/ref` stays byte-for-byte the auditable oracle it is today — we do
  **not** optimize the reference model;
- `bluesv/fusion` is reused as-is (it is already host-only and
  backend-agnostic by design);
- all new code lives in a new `bluesv/cpu/` package plus one new runner
  module, and the only edits to existing files are additive (a test fixture
  param, a benchmark backend entry, an `ngpus == 0` branch in the
  cuquantum-benchmarks adapter).

Non-goals: multi-node CPU, complex128-first tuning, beating qsim. The GPU
engine remains the production path; this gives bluesv an honest CPU number.

## 1. What the investigation measured (2026-09-01, large-class box)

Environment: 20 CPUs with full **AVX-512** (avx512f/dq/bw/vl/vnni…), numba
0.61.2 and numpy 1.26.4 already in the read-only base env — **no new
dependency is needed**. Numba's LLVM backend targets the host CPU by default,
so AVX-512 code generation comes for free; "use AVX" here means "write loops
LLVM can auto-vectorize and verify it did", not intrinsics.

Spike kernels (scratchpad `spike_numba_apply.py`, `spike3_axpy.py`; the
winning kernel is inlined in section 3) — an in-place `@njit(parallel=True,
fastmath=True, cache=True)` gate application with no index arrays, checked
against `bluesv.ref.apply_matrix`:

| measurement (complex64) | bluesv.ref | Numba spike | qsim-cpu (20 thr) |
|---|---:|---:|---:|
| one fused k=4 gate, n=26 | 1.70 s | 132 ms (scalar) | — |
| one k=1 gate, n=26 | 6.27 s | 47 ms (21.5 GiB/s pass bw) | — |
| full random circuit n=26 d=10 (36 fused records) | 85 s | **2.01 s** (AXPY form) | 0.76 s |

- Correctness: full-circuit max|Δ| vs `bluesv.ref` = 6.6e-9 at n=18;
  final-state norm at n=26 = 1.00000004 (float64-accumulated). One trap worth
  recording: `np.vdot` on a 2^26 complex64 vector accumulates in float32 and
  reports norm ≈ 0.9923 for a perfectly normalized state — always check norms
  in float64.
- The AXPY inner-loop form (`out[:] += m.T[s, :] * v[s]`) is 2.2x faster
  than the naive dot-product form because LLVM vectorizes across the 2^k
  outputs; the dot form serializes on the accumulator chain.
- Memory: the kernel is strictly in place — one sv plus per-thread 2^k-sized
  scratch — so the ratio-1.0 goal is structural, not aspirational (to be
  confirmed with the harness in milestone CPU2).
- Remaining 2.6x gap to qsim is compute-bound vectorization quality, not
  memory bandwidth (k=1 already runs at ~21 GiB/s; k=4 at ~15 GiB/s after the
  AXPY change). Section 5 lists the tuning levers.

## 2. Architecture: where the new code goes

```
bluesv/cpu/
  __init__.py      exports CpuStateVec (+ the njit kernels for direct use)
  kernels.py       @njit kernels: apply_matrix (k specialized paths),
                   controlled-base enumeration, initialize
  engine.py        CpuStateVec: the same NumPy-facing method surface as
                   bluesv/gpu/npwrap.BlueStateVec / tests/realsv.RealStateVec.
                   Hot ops call kernels.py; everything else (gen-perm, pauli
                   rotation, measure/collapse, expectation, swap_index_bits,
                   sampler) DELEGATES to bluesv.ref, so the class is complete
                   and differential-testable from day one.  Workspace-size
                   queries return 0.
bluesv/cpusim.py   CpuRunner: mirrors CirqRunner's interface
                   (compile/apply_all/sample/bit_string_matrix/state_vector/
                   close), reuses bluesv.fusion.fuse, no cupy import.
```

Why a class that mirrors `npwrap.BlueStateVec`: the differential suite is
already parametrized over backends via one list
(`bluesv/tests/conftest.py: BACKENDS = ["real", "gpu"]`). Adding `"cpu"`
there + a branch in `_make_backend` points the **entire existing test suite**
at the new engine with a ~5-line diff. Ops that delegate to `ref` pass
trivially; ops we later optimize keep their proofs.

Lowering (Cirq circuit → `(matrix, targets, controls, control_values)`
records): `CirqRunner.compile`'s body is pure host work but lives in a module
that imports cupy at import time. Recommended: move that body into a new
`bluesv/lower.py` (move-only; `CirqRunner.compile` becomes a one-line
delegation) so `CpuRunner` shares it. This is the single touch to
`cirqsim.py`; it changes no behavior and no GPU call. Fallback if even that
is unwanted: duplicate the ~30 lines the way
`benchmarks/randcirc_mem_cpu.py: lower_circuit` already does, and accept the
third copy.

Precision policy: unlike `ref` (which always accumulates complex128 for
auditability), the CPU engine computes in the sv dtype — the same contract as
cuStateVec `COMPUTE_32F`/`COMPUTE_64F` and as our GPU engine. Fusion still
composes matrices in complex128 and casts once at emit, so per-record
accuracy matches the GPU path, and the existing differential tolerances
(tuned for the GPU backend vs ref) should transfer unchanged.

## 3. Kernel design

The core loop, as validated by the spike (complex64 shown; the same source
compiles for complex128 via Numba's multi-dispatch):

```python
@njit(parallel=True, fastmath=True, cache=True)
def apply_k(sv, mT, low_masks, offsets, cbits_or, n_free, k):
    # mT:        m.T, C-contiguous (2^k x 2^k), sv dtype
    # low_masks: (1<<b)-1 for each insertion bit b = sorted(targets+controls)
    # offsets:   offsets[s] = deposit_bits(s, targets)
    # cbits_or:  OR-mask of control bits at their required-1 positions
    # n_free:    n - k - n_controls
    dim = 1 << k
    ngroups = 1 << n_free
    chunk = 256 if ngroups >= 256 * 64 else 1
    for c in prange(ngroups // chunk):
        v = np.empty(dim, sv.dtype); out = np.empty(dim, sv.dtype)
        for g in range(c * chunk, (c + 1) * chunk):
            base = np.int64(g)
            for j in range(len(low_masks)):        # insert a 0 bit at each
                lm = low_masks[j]                  # target/control position
                base = ((base & ~lm) << 1) | (base & lm)
            base |= cbits_or                       # pin control bits
            for s in range(dim):
                v[s] = sv[base + offsets[s]]; out[s] = 0
            for s in range(dim):                   # AXPY form: vectorizes
                vs = v[s]                          # across the dim outputs
                for r in range(dim):
                    out[r] += mT[s, r] * vs
            for r in range(dim):
                sv[base + offsets[r]] = out[r]
```

Decisions baked into this shape:

- **No index arrays, no gather matrices.** The zero-bit-insertion walk
  replaces `ref`'s `group_indices` (whose 2^n int64 arrays are exactly the ~7x
  memory overhead the sweep measured). Everything is O(2^k) scratch per
  thread.
- **Controls cost nothing per amplitude.** A record with peeled controls
  (post-fusion these exist only when `targets+controls` exceeded the fusion
  cap) enumerates only matching groups: insert zero bits at
  `sorted(targets + controls)`, then OR in the required control values.
  Anti-controls (required value 0) fall out of the same OR mask.
- **Chunked `prange`**, buffers hoisted per chunk: distinct groups write
  disjoint index sets (the insertion walk is a bijection), so the parfor is
  race-free by construction.
- **Small-n serial path.** Parallel dispatch has a fixed cost; below
  ~2^16 groups call a serial twin of the kernel (same body, `range` for
  `prange`) so n≤16 circuits don't pay thread overhead — qsim's ~10 ms
  small-n floor is the cautionary tale.
- **`cache=True`** amortizes JIT cost across processes. First-compile is
  ~1–3 s per (dtype, parallel/serial) signature. Note the cache lands in
  `__pycache__` next to the source on the network share; that is fine for
  exact-path reads, but if concurrent sessions ever make it flaky, set
  `NUMBA_CACHE_DIR` to local disk. The fork-per-point benchmark harness also
  benefits: a parent that has compiled hands children the compiled code via
  fork.
- **Fork safety:** the benchmark harness forks children after importing
  numba. Numba's default threading layer can pick TBB/OpenMP, which is not
  fork-safe once a parallel region has run in the parent. Rule: the parent
  process must not run a parallel kernel before forking (the harness already
  obeys this — all simulation happens child-side), or set
  `NUMBA_THREADING_LAYER=workqueue`. Document both in the module docstring.
- Guards: `apply_matrix` validates like `ref` does (via the same
  `check_bits` / `check_compute_type` helpers — import them from
  `bluesv.ref`, don't copy), then dispatches. `adjoint` is handled by
  conjugate-transposing the matrix host-side. k > 6 (shouldn't happen at
  fusion cap 4) falls back to `ref.apply_matrix`.

## 4. Milestones

**CPU1 — kernels + engine + tests.**
`bluesv/cpu/kernels.py`, `engine.py` with fast `apply_matrix` +
`initialize_state_vector`, ref-delegation for the rest; `BACKENDS += ["cpu"]`
in `conftest.py` (skip the GPU-only workspace-fixture tests for it).
*Accept:* full differential suite green for the `cpu` param on a CPU-only
box; `apply_matrix` agreement with ref at the tolerances the gpu backend
already meets.

**CPU2 — benchmark it.**
Add a `bluesv-cpu` runner to `benchmarks/randcirc_mem_cpu.py: RUNNERS`
(same lowering+fusion path as `bluesv-ref`, engine calls instead of ref
calls), rerun the sweep, update `docs/RESULTS_randcirc_mem_cpu.md` with
a third column.
*Accept:* ratio ≤ 1.05 for n ≥ 26 (fit slope ~1.00 like qsim's); n=26 d=10
best_s ≤ 2.5 s; n=30 no longer skipped (projected ~35 s/rep at current
speed — finally a real bluesv CPU number at the GPU sweep's top size).

**CPU3 — runner + integration.**
`bluesv/cpusim.py: CpuRunner` (reusing `bluesv.fusion`, shared lowering per
section 2, sampling via `ref.Sampler` — cumsum+searchsorted is one pass and
not the bottleneck); `integration/backend_bluesv.py` maps `--ngpus 0` (the
suite's "CPU" convention) to `CpuRunner` instead of raising.
*Accept:* `test_cirqsim.py`-style parity tests for CpuRunner vs CirqRunner
lowering; a cuquantum-benchmarks circuit run end-to-end on CPU with correct
Simon post-processing.

**CPU4 — close the 2.6x (tuning, optional/iterative).**
In descending expected value:
1. **Planar float32 re/im arithmetic** (view the sv as float32 pairs or carry
   re/im arrays through the inner loop): complex mul via fastmath on
   interleaved complex is LLVM's weakest spot; planar form typically
   vectorizes to clean FMA. Verify with `apply_k.inspect_asm()` — look for
   `zmm`/`ymm` FMA in the AXPY loop; that check is the "AVX" acceptance test.
2. **Block-contiguous variant**: when `min(targets) >= b`, 2^b consecutive
   groups are unit-stride in memory; a kernel with the SIMD lanes across
   groups (instead of across the 2^k outputs) is pure streaming loads/FMA.
   Dispatch on target layout; keep the AXPY kernel for low-bit targets.
3. **k=1 / k=2 specializations** with fully unrolled 2x2 / 4x4 updates
   (the spike's k=1 already hit ~21 GiB/s; these mop up circuits run with
   fusion off).
4. Thread-scaling and chunk-size sweep; consider
   `numba.set_num_threads` plumbing from a `cpu_threads` arg.
*Accept:* n=26 d=10 within 1.5x of qsim-cpu, or a written note on why the
remaining gap is structural (qsim has hand-written AVX-512 shuffle kernels
for low-bit targets; matching those may not be worth Numba contortions).

## 5. Risks and mitigations

- **Numba parfor typing quirks** (hit one in the spike: variable-distance
  shifts inside `prange` mistype): keep kernels to constant-shift mask
  arithmetic, which also generates better code. Bounds bugs segfault rather
  than raise (no bounds checking) — every kernel change reruns the
  differential suite before benchmarks; keep `NUMBA_BOUNDSCHECK=1` in a debug
  test.
- **fastmath vs correctness**: fastmath allows reassociation only; the
  differential tolerance vs ref is the guard, and the spike shows 1e-9-scale
  agreement.
- **Numba absent in some env**: base env has it; still, `bluesv/cpu`
  imports numba lazily and raises a clear error, so importing
  `bluesv` itself never requires numba (mirrors how `bluesv.gpu` needs cupy
  but `bluesv.ref` needs nothing).
- **GPU regression risk**: none by construction — the only shared-file edits
  are the conftest param, the benchmark runner entry, the `ngpus == 0` branch,
  and (optional) the move-only lowering extraction. `git diff` under
  `bluesv/gpu/` must stay empty; make that a review checkbox.

## 6. Effort estimate

CPU1 ~1 day (kernel exists; engine glue + test wiring). CPU2 ~half day
(mostly the sweep's wall clock). CPU3 ~1 day. CPU4 open-ended, first two
levers ~1 day each. Total to a publishable RESULTS update: ~2.5 days.
