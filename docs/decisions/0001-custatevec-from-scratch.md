# 1. Recreate cuStateVec from scratch ("bluesv")

> Moved verbatim from the repo root (`PLAN_custatevec_from_scratch.md`) into
> the decision log on 2026-09-10; only this header block was added.

- **Date:** 2026-08-11
- **Status:** Accepted — founding plan; M0–M3 and M4 (multi-GPU) done
- **Follows:** — (first record)
- **Followed by:** [0002](0002-cirq-gate-fusion.md) (fusion in the caller,
  as §1.1 prescribes), [0003](0003-cpu-numba-avx.md) (the CPU engine the plan
  left as a stand-in reference model)

Goal: a from-scratch GPU state-vector primitives library that (a) is API/semantics-compatible
with NVIDIA cuStateVec's core surface, and (b) can run NVIDIA's benchmark suite
(`benchmarks/` in NVIDIA/cuQuantum — renamed `nv-quantum-benchmarks` as of v0.5.0).

Sources digested: arXiv 2308.01999 (`2308.01999v1.txt` here), the benchmarks repo source,
NVIDIA docs + `cycustatevec.pxd` (exact C signatures). Reference copies
(`cycustatevec.pxd`, benchmark runner sources) were kept outside the repository.

---

## 1. Key realizations that shape the plan

1. **cuStateVec is not a simulator — it's a primitives library.** The user owns the SV
   buffer (a bare device pointer, 2^n complex amplitudes, little-endian: index bit 0 = LSB
   = qubit 0). Nearly all ops are in-place; the handle carries a small (~tens of MB)
   workspace; bigger ops use a two-call `GetWorkspaceSize` → `Execute(extraWorkspace)`
   pattern. This makes a reimplementation very tractable: no circuit IR, no fusion engine
   (fusion lives in the *callers*, e.g. qsim), no scheduler — just ~15 core device kernels
   plus plumbing.
2. **All randomness is caller-supplied** (`randnum ∈ [0,1)` args everywhere). The library
   is deterministic given inputs → golden-file differential testing against real
   cuStateVec (or a CPU model) is exact, not statistical.
3. **The benchmark suite is performance-only — there is no correctness gate.** "Passing"
   = running to completion and posting competitive timings. Correctness must be our own
   test suite. Only the `simon` circuit benchmark would visibly misbehave on wrong output.
4. **The benchmark's `api` mode exercises a tiny surface**: handle create/destroy/
   set_stream/get_version, `ApplyMatrix(+GetWorkspaceSize)`,
   `ApplyGeneralizedPermutationMatrix(+GetWorkspaceSize)`, and the Sampler quintet
   (`SamplerCreate/Preprocess/Sample/Destroy`, sizes from Create). That is the minimal
   ABI for milestone 1.
5. **Gate application is memory-bandwidth-bound** up to ~5 targets (C64) / 6 (C128) on
   H100. Performance target is a bandwidth fraction, not FLOPs: NVIDIA reports >70% of
   peak sustained, 90% best-case (H100), 78–83% (A100). Total sim time ∝ number of
   kernel launches, so per-call overhead matters too.
6. **Distribution = index-bit swapping, nothing else.** Keep targets local; when a gate
   hits a "global" bit (the bits selecting the sub-SV/rank), swap it with a local bit
   (data exchange), update the qubit→index-bit map, apply locally. All multi-GPU/multi-
   node APIs (`MultiDeviceSwapIndexBits`, Communicator/Scheduler/SVSwapWorker) exist to
   serve this one pattern.

## 2. Success criteria

- **C1 (correctness):** bit-exact (up to fp rounding tolerance) agreement with real
  cuStateVec — or with a NumPy reference model — on a randomized differential test suite
  covering every implemented API, both precisions, 1–6 targets, controls/anti-controls,
  adjoint, row/col layouts.
- **C2 (benchmark, api mode):** `nv-quantum-benchmarks api --benchmark apply_matrix|
  apply_generalized_permutation_matrix|cusv_sampler` runs unmodified against our library
  (via a binding shim, §6) and reports sane bandwidth numbers.
- **C3 (benchmark, circuit mode):** at least one circuit backend runs all 9 workloads
  (qft, iqft, ghz, simon, hidden_shift, qaoa, qpe, quantum_volume, random) end to end;
  `simon`'s post-processing succeeds (the only implicit correctness check).
- **C4 (performance, stretch):** ≥70% of the machine's peak memory bandwidth on the
  `apply_matrix` benchmark for 1–4 targets at max qubit count that fits.

## 3. Milestones

### M0 — CPU reference model + test harness (no GPU needed)
A small NumPy implementation of every API's semantics (apply_matrix with controls/
adjoint/layout, generalized permutation D·P, Pauli rotation e^{iθP}, abs2sum, collapse,
batch measure, sampler, expectation). This is the oracle for all later differential
tests and forces us to nail the semantics (bit ordering, control conventions, `norm`
renormalization contract, sampler output orders) before writing CUDA.
Deliverable: `bluesv/ref/` + pytest suite. Runs on this machine (no GPU required).

### M1 — Core single-GPU library, benchmark-api surface
Language: CUDA C++ (or CuPy RawKernel prototype first — see §8). Implement:
- Handle (`Create/Destroy/GetVersion/GetProperty/GetErrorName/String`), stream binding,
  default workspace + `SetWorkspace`, two-call workspace pattern.
- `InitializeStateVector` (ZERO/UNIFORM/GHZ/W).
- `ApplyMatrix` + workspace query: the flagship kernel (§4).
- `ApplyGeneralizedPermutationMatrix` + query: diagonal and/or permutation.
- Sampler quintet (§5).
Exit: C2 passes; differential tests vs M0 pass on GPU.

### M2 — Framework-completeness surface (what qsim/Aer/PennyLane actually call)
- `ApplyPauliRotation` (exp(iθP); note callers pass θ=−angle/2 for standard rotations).
- `Abs2SumOnZBasis`, `Abs2SumArray` (masked marginals).
- `CollapseOnZBasis`, `CollapseByBitString` (caller supplies target squared norm).
- `MeasureOnZBasis`, `BatchMeasure` (+ collapse modes NONE / NORMALIZE_AND_ZERO / RESET).
- `ComputeExpectation` (dense, with residualNorm) and
  `ComputeExpectationsOnPauliBasis`.
- `TestMatrixType`, Accessor pair (low priority; rarely called).
Exit: C3 via a custom benchmark backend (§6a) running all circuit workloads.

### M3 — Performance push
Profile against C4: L2-flush-honest bandwidth on `apply_matrix` sweeps (the benchmark's
`--flush-cache` flag), kernel-launch overhead, workspace reuse. See §4 tactics.

### M4 (optional/stretch) — Multi-GPU, then multi-process
- `SwapIndexBits` (single device), `MultiDeviceSwapIndexBits` (P2P, SWITCH/FULLMESH hints).
- Distributed trio: `Communicator` (dlopen MPI shim), `DistIndexBitSwapScheduler`
  (plans swap batches; emits per-rank `SVSwapParameters`), `SVSwapWorker`
  (staged send/recv or CUDA-IPC P2P, chunked `Execute(begin,end)`).
- Distributed measurement/sampling glue: `BatchMeasureWithOffset`,
  `SamplerGetSquaredNorm` + `SamplerApplySubSVOffset`.
Out of scope unless multi-GPU hardware materializes: `SubSVMigrator` (host offload),
batched-SV APIs (`*Batched`), the new `custatevecEx*` layer, Logger/MathMode.

## 4. The flagship kernel: ApplyMatrix

Semantics: for k targets t₀..t_{k−1}, controls c with bit values v: for every index i
whose control bits match v, gather the 2^k amplitudes at indices formed by varying the
target bits of i, multiply by the 2^k×2^k matrix (optionally adjoint; row/col layout),
scatter back. In-place.

Design (per target count):
- **k = 1, 2 (dominant case):** one thread owns one 2^k-amplitude group. Enumerate
  groups by "compressed index" arithmetic: strip target+control bits from the linear
  thread id via precomputed masks (`pext`-style: sequence of shift/mask pairs, computed
  host-side once per call). Coalescing is naturally good when targets are high bits;
  when targets are among the lowest ~5 bits, adjacent threads touch strided addresses —
  handle via per-warp shuffle or small shared-memory staging.
- **k = 3..6:** matrix (up to 64×64 complex) in shared memory or constant memory; a
  thread block cooperatively loads a tile of amplitude groups into shared memory,
  applies the matrix as a small GEMV per group, writes back. This is the regime where
  cuStateVec's "optimized kernels for larger target counts" matter; stay memory-bound
  as long as possible (paper: up to 5 targets C64 on H100).
- **k > 6 (rare, from fused gates):** fall back to a workspace-using variant: matrix
  staged in extraWorkspace (this is what the two-call GetWorkspaceSize exists for),
  possibly multiple passes.
- **Controls:** fold into the index enumeration (skip non-matching indices entirely —
  a control halves the touched volume; benchmark computes bandwidth as
  2^(n−ncontrols)·2·itemsize/t, confirming NVIDIA also skips).
- Matrix can be host- or device-resident and higher precision than the SV
  (C128 matrix on C64 SV): normalize host-side to an internal device copy in the
  handle workspace.

GeneralizedPermutationMatrix: A = D·P. Pure-diagonal (P=null) is an elementwise
multiply keyed by target-bit pattern — trivially bandwidth-saturating (paper notes
diagonal kernels run at ~constant speed across matrix sizes). Pure permutation
(D=null): in-place index shuffle within each 2^k group. Both share the ApplyMatrix
index machinery.

PauliRotation: e^{iθP} = cos θ·I + i sin θ·P — closed form, one fused kernel, no
workspace; P's X/Y components pair index i with i XOR (x-mask), Z/Y contribute signs.

## 5. Sampler, measurement, expectation

- **Sampler:** `Create` snapshots nothing but sizes (returns extra-workspace size —
  note: from Create, no separate query). `Preprocess` builds the cumulative
  distribution: block-level abs² partial sums over the SV → device prefix sum
  (workspace holds block sums; a hierarchical/CUB-style scan, or store only per-block
  sums and do the fine scan at sample time). `Sample` maps each caller-supplied
  randnum to a bitstring via binary search over block sums then within-block scan;
  supports `RANDNUM_ORDER` vs `ASCENDING_ORDER` (ascending ⇒ one monotone sweep,
  cheaper) and packs the selected `bitOrdering` bits into int64 outputs. Non-collapsing;
  stale after any gate (caller re-preprocesses).
- **Abs2SumArray:** masked marginal histogram — atomically (or via segmented reduction)
  accumulate |amp|² into 2^len bins keyed by the permuted `bitOrdering` bits.
- **Measure/collapse:** compose abs2sum + a threshold pick on the caller's randnum +
  a zero-and-scale kernel (scale = 1/√norm, `norm` given by caller in Collapse* — the
  API deliberately lets callers fuse their own prob computation with collapse).
- **Expectation:** ⟨ψ|A|ψ⟩ = reduction over groups of (amp† · A·amp); reuse ApplyMatrix
  gather machinery + a block reduction into the workspace; report imaginary residual
  in `residualNorm`. Pauli-basis version: per-string sign/flip masks + one reduction
  per string, no workspace.

## 6. Benchmark integration — three routes, in order of effort

a) **Custom backend class (cheapest, M2/C3).** The suite has no plugin mechanism;
   edit the package: new file in `nv_quantum_benchmarks/backends/` subclassing
   `Backend` (`__init__(ngpus, ncpu_threads, precision, *args, **kwargs)`, must set
   `self.version`; `preprocess_circuit(...)→dict`; `run(circuit, nshots)→{'results',
   'post_results', 'run_data'}`), register in `backends/__init__.py`, add defaults in
   `config.py`. Caveat: frontend↔backend compatibility is prefix-hardcoded in
   `run.py` — name it e.g. `qsim-bluesv` to ride the cirq rule, or patch run.py.
   Our thin driver walks the frontend circuit and calls our C API.
b) **Binding shim for `api` mode (C2).** The api benchmarks import
   `cuquantum.bindings.custatevec`. Provide a Python package that shadows that module
   (same function names/enums: `create`, `set_stream`, `apply_matrix`,
   `apply_matrix_get_workspace_size`, `apply_generalized_permutation_matrix(+ws)`,
   `sampler_create/preprocess/sample/destroy`, `get_version`, `MatrixLayout`,
   `SamplerOutput`) over our library via ctypes/cython. Zero benchmark changes.
c) **Full ABI clone `libcustatevec.so` (stretch).** Match `custatevec.h` symbol-for-
   symbol; then unmodified qiskit-aer (`aer-cusv`), qsim (`qsim-cusv`) and
   cuquantum-python load *our* .so via LD_PRELOAD/LD_LIBRARY_PATH. Strongest form of
   "passing NVIDIA's benchmark". Requires matching opaque-struct handling (all opaque
   → fine), enum values (documented: e.g. `MATRIX_LAYOUT_COL=0/ROW=1`,
   `COMPUTE_32F=1<<2`, `COMPUTE_64F=1<<4`), and `custatevecGetVersion()` semantics.

## 7. Testing strategy

- **Oracle chain:** M0 NumPy model ⇔ our GPU kernels (exact given same fp order caveats;
  use tolerance ~1e-6 C64 / 1e-12 C128). Where real cuStateVec is available (any cloud
  GPU box with `pip install cuquantum-python`), run the same differential suite against
  it to validate the *oracle*, catching convention mistakes (bit order, adjoint,
  layout, θ sign in PauliRotation).
- **Property tests:** unitarity preservation of ‖ψ‖; ApplyMatrix(U†)∘ApplyMatrix(U)=id;
  diagonal path ≡ dense path for diagonal matrices; sampler empirical dist vs
  Abs2SumArray (χ² on deterministic randnum grids).
- **End-to-end:** GHZ/QFT/QPE circuits with known closed-form states; `simon`
  benchmark's null-space post-processing as the integration smoke test.
- Determinism everywhere: caller-supplied randnums make all of this exact/replayable.

## 8. Environment & sequencing pragmatics

- **This machine has no GPU and ~15 GB RAM** — M0 (reference model + semantics tests,
  ≤20 qubits) is fully local; all CUDA work (M1+) needs a GPU box (cloud A100/H100 or
  any consumer GPU for functional work; bandwidth targets in C4 are per-machine
  fractions so a consumer GPU is fine for development).
- **Prototype path:** consider writing M1 kernels first as CuPy `RawKernel`s driven
  from Python (fast iteration, benchmark shim (§6b) trivially satisfied), then port
  the stabilized kernels into the C ABI library (§6c) with the Python layer becoming
  the binding. This front-loads C2 and defers C++ plumbing.
- Benchmark suite deps: `cupy` is imported unconditionally (suite won't run at all
  without CUDA), `cuquantum-python>=25.06` unless a `cuquantum` module is already
  importable — our shim (§6b) can satisfy that import check.

## 9. Risks / open questions

- **Exact perf parity is the hard part**, not correctness: NVIDIA's 90%-of-peak cases
  imply careful handling of low-bit-target coalescing and multi-target shared-memory
  tiling. Budget most of M3 for the k≤2 low-target-bit cases and k=4–5 tiling.
- Kernel-level details are undocumented (thread mapping, when workspace is actually
  used) — we infer from the workspace-size query behavior of the real library
  (probe it on a GPU box and record sizes as fixtures).
- ABI-clone route (§6c) risks chasing version drift (the 25.x `custatevecEx*` layer
  that new qsim uses); pin to the classic API and one header version (e.g. 23.03,
  matching the paper) and state that explicitly.
- Multi-node (M4) is unvalidatable without a multi-GPU allocation; keep it
  design-only until hardware exists.
