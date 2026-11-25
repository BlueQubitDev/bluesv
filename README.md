# bluesv — a from-scratch state-vector simulator

Two packages, pinned to the **1.6.0 / cuQuantum 24.08** API
(`custatevecGetVersion() == 1600`, the classic `cuquantum.custatevec` module
layout — *not* the newer `cuquantum.bindings.custatevec`):

| | | status |
| --- | --- | --- |
| `bluesv.ref` | pure-NumPy reference model of cuStateVec's semantics | **M0 done** |
| `bluesv.gpu` | the GPU library: CuPy `RawModule` kernels behind the same API | **M1 + M2 + M3 done** |

`bluesv.ref` is the oracle. Every convention it encodes (bit ordering, control
values, adjoint, matrix layout, θ sign, normalization contracts, output
orderings) is validated **differentially against the real cuStateVec running on
the GPU** — the real library is the ground truth for the model, and the model is
in turn the oracle for `bluesv.gpu`.

## Layout

```
src/bluesv/
  __init__.py
  ref/                    pure-NumPy reference model (no GPU, no cupy)
    enums.py              MatrixLayout / ComputeType / Pauli / CollapseOp / ...
    indexing.py           pdep/pext bit machinery, group enumeration, controls
    apply.py              apply_matrix, apply_generalized_permutation_matrix,
                          apply_pauli_rotation, compute-type validation
    measure.py            abs2sum_on_z_basis, abs2sum_array, collapse_on_z_basis,
                          collapse_by_bit_string, measure_on_z_basis, batch_measure
    sampler.py            Sampler (create/preprocess/sample/get_squared_norm/destroy)
    expectation.py        compute_expectation, compute_expectations_on_pauli_basis
    initialize.py         initialize_state_vector (ZERO/UNIFORM/GHZ/W)
  gpu/                    the GPU library (needs cupy + an NVIDIA GPU)
    _source.py            all CUDA C++ kernels, as one NVRTC translation unit
    _module.py            RawModule compilation + templated-kernel lookup
    _helpers.py           pointer marshalling, by-value structs, index planning
    handle.py             handle / stream / workspace (+ bump allocator)
    api.py                the cuStateVec-shaped functions (device pointers in)
    npwrap.py             BlueStateVec: the same API behind NumPy arrays
  tests/
    realsv.py             REAL cuStateVec behind the same signatures as bluesv.ref
    conftest.py           seeded RNG helpers, tolerances, backend fixture
    test_apply_matrix.py  test_gen_perm_matrix.py  test_pauli_rotation.py
    test_measure.py       test_sampler.py          test_expectation.py
    test_initialize.py    test_properties.py       test_workspace_fixture.py
    test_gpu_backend.py   bluesv.gpu-only paths (handle, k>6, n>=18 sampler, ...)
  cirqsim.py              CirqRunner: replays a Cirq circuit on bluesv.gpu
  shim/                   api-mode interposer (shadows cuquantum.custatevec)
    __init__.py           install() / install_if_enabled()
    custatevec.py         the shadow module: pointer marshalling onto gpu.api
    bench.py              `python -m bluesv.shim.bench` wrapper launcher
  integration/            circuit-mode backend for nv's benchmark package
    backend_bluesv.py     the `cirq-bluesv` Backend subclass (canonical copy)
    install.py            copies/registers it into the vendored suite
  tools/
    probe_workspace_sizes.py   records the real library's workspace-size grid
    perf_smoke.py              effective-bandwidth smoke test for bluesv.gpu
  fixtures/
    real_workspace_sizes.json  the recorded grid (plan section 9)
```

State vectors are 1-D NumPy arrays of `complex64` / `complex128` with
`2**n_index_bits` entries (device pointers to the same, in `bluesv.gpu.api`).
All gate ops mutate in place, as in the C API.

## Installing

The package is built with `pip` from `pyproject.toml` (scikit-build-core +
CMake), which also compiles the CPU extension `bluesv.cpu._native` (an
AVX-512 and an AVX2+FMA instance of the same kernels, one chosen at import)
from `src/bluesv/cpu/native/kernels.cpp` with pybind11. A C++17 compiler is all
the host needs; `cmake`, `ninja`, `pybind11` and the backend are fetched into
an isolated build environment automatically.

```bash
cd <repo root containing pyproject.toml>
pip install .                 # regular install, ~1 min for the extension
pip install -e .              # editable: Python edits are live, re-run to
                              # rebuild the extension after touching kernels.cpp
pip install ".[cpu,gpu,cirq]" # with the optional engines (see below)
pip install ".[test]"         # everything the test suite imports
```

`bluesv.ref` needs only NumPy. The rest is opt-in through extras: `gpu` adds
CuPy for `bluesv.gpu` / `bluesv.multigpu` / the shim, and `cirq` adds
`cirq-core` for `bluesv.cirqsim` / `bluesv.cpusim`. The `cpu` extra is empty:
Numba is no longer needed by anything (the Numba kernels were removed, ADR
0004).

The CPU engine `bluesv.cpu` (and `bluesv.cpusim`, which runs on it) *is* the
built C++ extension: it requires `pip install .` with a C++17 toolchain and an
x86-64 CPU with AVX2 and FMA at run time, and there is no pure-Python
fallback. If the extension is missing, or the CPU lacks AVX2 with FMA,
`import bluesv.cpu` raises `ImportError` naming the requirement, and such a
machine has `bluesv.ref` only. The extension is skipped on non-x86-64 hosts,
and can be turned off explicitly with `pip install . -C cmake.define.BLUESV_BUILD_NATIVE=OFF`, with
the same result. `bash src/bluesv/cpu/native/build.sh` still works as a quick
manual rebuild of the in-tree `.so` without going through pip.

The extension carries two instances of the same kernels and picks one when it
is imported: the AVX-512 instance whenever the CPU reports AVX-512 (Intel,
AMD Zen 4 and Zen 5), the AVX2+FMA instance otherwise (Zen 2, Zen 3 and
older). `bluesv.cpu.engine.ISA` (equivalently `bluesv.cpu._native.ISA`) is
`"avx512"` or `"avx2"` and says which one runs; `BLUESV_CPU_ISA=avx2` in the
environment forces the AVX2 instance on an AVX-512 machine, which is how the
test suite and the benchmarks exercise it without an AMD box. On the AVX2
instance the fused gate path is roughly 1.5x slower than the AVX-512 instance
on the same core; that is the narrower datapath, not a bug
([ADR 0005](docs/decisions/0005-cpu-avx2-second-build.md)).

To ship the CPU build as a wheel, run `./build_wheel.sh` at the repo root. It
compiles the extension against glibc 2.17 through the zig-backed compiler,
verifies and retags the result with `auditwheel` as
`manylinux_2_17_x86_64` (so it installs on any x86-64 Linux, AVX2+FMA still
needed at run time for the native path), and smoke-tests the finished file
against `bluesv.ref`. The wheel lands in `dist/`; `./build_wheel.sh --local`
skips the portability step and gives a `linux_x86_64` wheel for this image
only. `./build_wheel.sh --help` lists the options.

## Running the tests

```bash
cd <repo root containing pyproject.toml>
python -m pytest                            # both backends (~1600 cases, ~15 s)
python -m pytest -k gpu                     # bluesv.gpu only
python -m pytest -k real                    # real cuStateVec only
python -m pytest src/bluesv/tests/test_cpu_native.py   # the C++ extension
BLUESV_CPU_ISA=avx2 python -m pytest -k cpu           # same, on the AVX2 instance
```

(`pyproject.toml` sets `testpaths = ["src/bluesv/tests"]` and `-q`.)

The `real` fixture in `src/bluesv/tests/conftest.py` is **parametrized over two backends** —
NVIDIA's cuStateVec and `bluesv.gpu` — so every differential case runs against
both, against the same reference model. That makes each assertion a three-way
ref / cuStateVec / bluesv.gpu agreement check with no duplicated test code.
Tests that pin the *real* library's own behaviour (the workspace-size grid) use
the separate `real_only` fixture.

Requires an NVIDIA GPU with `cupy` and `cuquantum-python` 24.08 (the whole
suite is differential, so it skips without them). Everything is seeded and
deterministic — cuStateVec takes all randomness as caller-supplied `randnum`
arguments, so there is nothing statistical here.

Regenerate the workspace-size fixture with:

```bash
python -m bluesv.tools.probe_workspace_sizes
```

## Conventions this model pins down

| Item | Verified behaviour |
| --- | --- |
| Index bits | little-endian; index bit `b` == qubit `b`, bit 0 == LSB |
| Matrix sub-index | `sub = Σ_j bit_{targets[j]}(i) << j` — **`targets[0]` is the LSB** |
| `MatrixLayout` | `COL = 0`, `ROW = 1`; ROW ⇒ C-contiguous buffer, COL ⇒ Fortran |
| `adjoint` | conjugate transpose of the logical matrix |
| `control_bit_values[j]` | required value of index bit `controls[j]`; `0` = anti-control, empty ⇒ all 1 |
| Precision pairing | matrix may be *higher* precision than the SV, never lower; `compute_type` must match the SV precision (C64 ⇒ DEFAULT/32F, C128 ⇒ DEFAULT/64F), otherwise `INVALID_VALUE` |
| `apply_pauli_rotation` | applies **`exp(+iθP)`** = `cos θ·I + i sin θ·P`; callers wanting `R_P(angle)=exp(-i·angle/2·P)` pass `θ = -angle/2`. `Pauli.I` entries are legal and act trivially |
| Generalized permutation | `A = D·P` with `A[i, permutation[i]] = diagonals[i]`, i.e. `(A v)[i] = d[i]·v[perm[i]]`; either factor may be null |
| `abs2sum_array` | output index bit `j` == SV index bit `bit_ordering[j]` (little-endian); `mask_bit_string[j]` constrains SV bit `mask_ordering[j]` |
| `collapse_*` | caller supplies the **squared** norm; the library zeroes the complement and scales survivors by `1/√norm` and does *not* recompute it (a wrong `norm` yields an unnormalized SV) |
| `measure_on_z_basis` | parity 0 iff `randnum < abs2sum0/(abs2sum0+abs2sum1)`; `randnum ∈ [0,1)` is enforced |
| `batch_measure` | the cumulative marginal is enumerated over the measured bits in **ascending SV bit position** order — `bit_ordering` only decides which output slot each measured bit lands in. Normalized by the total squared norm; `NORMALIZE_AND_ZERO` renormalizes to unit norm |
| Collapse modes | cuStateVec 1.6.0 has exactly **two**: `NONE` and `NORMALIZE_AND_ZERO`. There is **no `RESET`** in the C API — callers express reset as a collapse onto the all-zero bit string |
| Sampler | cumulative distribution over the linear SV index, normalized internally (the SV need not be normalized); `randnum → first i with cumulative[i] > randnum`; output bit `j` == SV index bit `bit_ordering[j]`, packed little-endian into `int64` |
| `SamplerOutput` | `RANDNUM_ORDER` = one result per randnum in randnum order; `ASCENDING_ORDER` = the same multiset **sorted by bit-string value** (not sorted by randnum) |
| `compute_expectation` | `basis_bits[0]` is the LSB of the matrix index; the value is returned verbatim (complex for non-Hermitian observables). `residualNorm` is documented as unavailable in this version and really is left uninitialized — the model returns `0.0` and no test compares it |
| `initialize_state_vector` | ZERO `|0…0⟩`; UNIFORM `2^{-n/2}Σ|i⟩`; GHZ `(|0…0⟩+|1…1⟩)/√2`; W `n^{-1/2}Σ_q|2^q⟩` |

## Workspace-size observations (for M1)

Recorded in `src/bluesv/fixtures/real_workspace_sizes.json` over `n_index_bits` 10–24
(step 2), `n_targets` 1–8, `n_controls` 0–2, both precisions, adjoint on/off,
host-resident matrices:

* `apply_matrix`: **0 bytes for ≤ 5 targets**; ≥ 1 MiB from 6 targets up. Above
  the 1 MiB floor the size grows with `n_index_bits` and with
  `2^{-n_controls}`, and saturates at `n_index_bits = 22`
  (≈ 32 MiB C64 / 64 MiB C128).
* `apply_generalized_permutation_matrix`: **always 0** across the whole grid.
* `compute_expectation`: 0 for ≤ 4 basis bits, ≥ 1 MiB from 5 up (same shape as
  `apply_matrix`).
* Sampler `Create` extra workspace depends on `n_index_bits` **only** (not on
  `n_max_shots`): `8·2^n + 128` bytes for `n < 18`, `8·2^{n-10} + 128` for
  `n ≥ 18` — i.e. a full fp64 cumulative array below the threshold, and
  per-block sums with 1024-amplitude blocks above it.
* Handle default workspace on this box: 18 874 368 bytes (18 MiB).

---

# `bluesv.gpu` — milestones M1 + M2

A from-scratch GPU implementation of cuStateVec's single-GPU primitive set,
written as CuPy `RawModule` kernels driven from Python (plan section 8's
prototype path). No cuStateVec code, headers or kernels are involved; the only
thing borrowed is the *API shape*.

## Two entry points

```python
from bluesv import gpu

h = gpu.create()                       # opaque int handle, 18 MiB workspace
gpu.set_stream(h, my_stream.ptr)
gpu.apply_matrix(h, d.data.ptr, 4, n_index_bits, matrix, 4,
                 layout, adjoint, targets, len(targets),
                 controls, control_bit_values, len(controls), compute_type)
gpu.destroy(h)
```

* **`bluesv.gpu.api`** (re-exported at package level) mirrors the C signatures
  as wrapped in `src/bluesv/tests/realsv.py`: state vectors as raw **device** pointers,
  matrices/outputs as raw **host** pointers, `cudaDataType` ints for dtypes
  (`4` = `CUDA_C_32F`, `5` = `CUDA_C_64F`). CuPy/NumPy arrays are accepted
  anywhere a pointer is, which is what makes it pleasant from Python.
* **`bluesv.gpu.BlueStateVec`** wraps the same calls behind NumPy arrays,
  method-for-method identical to `bluesv.tests.realsv.RealStateVec` — this is what the
  differential suite drives.

## Kernel inventory (`src/bluesv/gpu/_source.py`)

One NVRTC translation unit, templated on the element type (`float`/`double`)
and instantiated through `name_expressions`.

| kernel | used by |
| --- | --- |
| `apply_matrix_small<T,K>` K=1..5 | `apply_matrix` — one thread per 2^k group, amplitudes in registers, matrix in static shared memory |
| `apply_matrix_stage<T,K,CONTIG,HASCTRL>` K=2..5 | `apply_matrix` when the targets are **low** index bits — a block owns one contiguous 2^(K+lognb)-amplitude window, streams it in and out linearly and does the group/lane transpose in padded shared memory. `CONTIG` = the `targets == 0..K-1` index-split fast path, `HASCTRL` = control bits inside the window |
| `apply_matrix_multi<T,K,MAT_SHARED>` K=3..6 | `apply_matrix` k=6 — 32 consecutive groups per warp on `threadIdx.x`, lanes on `threadIdx.y`, amplitudes staged lane-major in shared memory |
| `apply_matrix_generic<T>` | `apply_matrix` k=7..10 — one block per group, runtime dim |
| `apply_diagonal<T>` | diagonal-only `apply_generalized_permutation_matrix` — elementwise multiply, matrix index from a `pext` of the target bits |
| `apply_genperm<T>` | `D·P` and `P` — block-cooperative gather through shared memory |
| `pauli_diag<T>`, `pauli_pair<T>` | `apply_pauli_rotation` — `cos θ·I + i sin θ·P` fused; the pair kernel owns `{i, i^xor_mask}` in one thread |
| `abs2sum_z<T>` | `abs2sum_on_z_basis`, `measure_on_z_basis` |
| `abs2sum_bins<T>` | `abs2sum_array`, `batch_measure` |
| `abs2_array<T>` | sampler preprocess (`n < 18`) |
| `sampler_block_sums<T>` | sampler preprocess (`n ≥ 18`) — one warp per 1024-amplitude block, 32 coalesced loads per lane and a shuffle reduction, one fp64 out |
| `collapse_z<T>`, `collapse_bs<T>` | `collapse_on_z_basis`, `collapse_by_bit_string` |
| `expect_dense<T>` | `compute_expectation` |
| `expect_pauli<T>` | `compute_expectations_on_pauli_basis` |
| `sample_full`, `sample_block<T>` | `sampler_sample` below / above 18 index bits |

Every grouped kernel shares one index primitive, `expand_index`: a group id is
turned into a state-vector index by inserting a zero bit at each *fixed* bit
position (targets ∪ controls, or bins ∪ mask), lowest first, then OR-ing in the
required control values. The low-mask table is computed host-side once per call
and passed as a by-value struct. Non-matching indices are never enumerated, so
a control genuinely halves the touched volume — matching how NVIDIA's benchmark
computes bandwidth.

The complex multiply-accumulate at the heart of every `apply_matrix` kernel is
written as four explicit `__fma?_rn` intrinsics (`cfma()`), not as
`acc + m*v`: the compiler contracts `a*b+c` but will not *reassociate*
`acc + (a·b − c·d)`, so the natural spelling costs 6 instructions where 4 are
enough. From k=4 up these kernels are FMA-issue bound, which makes this the
single highest-leverage line in the file (see M3 below).

All reductions are deterministic: block partials go to a scratch array and are
summed by CuPy, never by floating-point atomics.

## Deviations from the real library

* **Workspace.** `*GetWorkspaceSize` returns **0 everywhere**. This matches the
  real library exactly for ≤ 5 `apply_matrix` targets / ≤ 4 expectation basis
  bits and for *all* `apply_generalized_permutation_matrix` calls; above those
  thresholds we return 0 where NVIDIA asks for ≥ 1 MiB, because our kernels
  keep the gate matrix in handle-owned memory instead (the workspace's bump
  allocator, or the handle's content-keyed matrix cache). Callers that
  honour the returned size keep working; a caller that *asserts* NVIDIA's exact
  numbers will not (hence the `real_only` fixture in
  `test_workspace_fixture.py`).
* **Sampler extra workspace** *is* reported exactly as the real library does:
  `8·2^n + 128` for `n < 18` (full fp64 cumulative) and `8·2^(n−10) + 128` for
  `n ≥ 18` (per-1024-amplitude block sums), a function of `n_index_bits` only.
  Both blueprints are implemented.
* **Limits.** ≤ 10 targets / basis bits (shared-memory bound), ≤ 64 fixed index
  bits. Beyond that we raise `ValueError` rather than fail silently.
* `residual_norm` from `compute_expectation` is `0.0` (NVIDIA leaves the output
  argument uninitialized in 1.6.0).

## Performance smoke test

```bash
python -m bluesv.tools.perf_smoke                                   # n=28, C64
python -m bluesv.tools.perf_smoke --n 27 --dtype complex128
```

Not a benchmark — no L2 flush, no sweep. It reports effective GB/s counted the
way `nv-quantum-benchmarks` does (`2^(n−n_controls)·2·itemsize / t`), so a
number here is directly comparable to the numbers in `baselines/`.

Measured on an A100 80GB PCIe (peak 1935 GB/s), `apply_matrix` at n=28, C64,
after milestone M3 — both target placements, since they exercise different
kernels (high = bits n−1, n−2, …; low = bits 0..k−1, which is what the
benchmark's `--ntargets N` does):

| k | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| high targets, GB/s | 1615 | 1567 | 1590 | 1564 | 985 | 328 |
| % peak | 83% | 81% | 82% | 81% | 51% | 17% |
| low targets, GB/s | 1622 | 1559 | 1584 | 1531 | 806 | 263 |
| % peak | 84% | 81% | 82% | 79% | 42% | 14% |

**k = 1..4 is ≥ 79 % of peak in both placements — plan criterion C4 (≥ 70 %
for 1–4 targets) is met**, and in single precision k=5 is *ahead* of the real
library (1.07x on high targets, 1.10x on low, in the n=30 api sweep). C128 at
n=27 matches for k ≤ 4 (low targets 1562, 1608, 1613, 1566) but not at k=5
(848): a C128 group is 512 bytes per thread, which is the one place the real
library is clearly ahead of us. See `docs/RESULTS_benchmarks_gpu.md`.

Controls shrink the touched volume, and the benchmark's bandwidth formula
charges only for what is touched, so a controlled call has less work to
amortize the strided enumeration over. Low targets with low controls, C64
n=28: k=1 782 / 487 GB/s (1 / 2 controls — the sector limit, see below),
k=2 1041 / 906, k=3 1397 / 1264, k=4 1188 / 1110, k=5 571 / 565.

The generalized-permutation diagonal fast path runs at ~1538 GB/s (79%)
independently of k, reproducing the constant-cost behaviour the cuStateVec
paper reports for diagonal kernels.

Per-call **host** cost of `apply_matrix` is ~16 µs, flat in n (M3 cut it from
~83 µs; see `docs/RESULTS_benchmarks_gpu.md`). That is what circuit mode pays per
gate on top of the kernel.

## What M3 did, and what is left

M3 (performance) is complete; the before/after story per optimization, with
the ours-vs-real table it moved, is in `docs/RESULTS_benchmarks_gpu.md`. In short:
the complex MAC became four explicit FMAs, low target bits got the
`apply_matrix_stage` kernel, the sampler got a dedicated block-sum kernel and
a warp-cooperative fine scan, and the per-call host path was cut from ~83 µs
to ~16 µs.

What is still slower than the machine (or than NVIDIA), in priority order —
each is a `TODO(M3)` comment at the relevant kernel:

1. **C128 at k = 5** — 0.51x (low targets) / 0.61x (high) of the real library
   in the n=30 sweep, the largest remaining gap. 32 complex128 amplitudes is
   512 bytes per thread, so the register kernel spills and
   `apply_matrix_stage` can only field a 32-thread block inside the 40 KiB
   shared budget. (C64 k=5 is *ahead* of the real library, 1.07x/1.10x, at
   985 / 806 GB/s — still only half of peak, same cause, smaller elements.)
2. **k = 6** — 328 (high) / 263 (low) GB/s, 17 %/14 % of peak. Genuinely
   compute-bound: 2^6 complex FMAs per amplitude is ~48 flop/byte, so
   bandwidth is the wrong yardstick. The real library is itself at 15 % of
   peak here and switches to a 32 MiB-workspace path. Would need register
   blocking plus an fp32x2 / tensor-core path.
3. **A low *control* bit at k=1** — 782 GB/s with one control, 487 with two.
   This is a **sector limit, not a defect**: with a control on a low index bit
   only half (a quarter) of every 32-byte sector is ever useful, and the
   dispatch deliberately keeps the register kernel here because staging cannot
   fix physics. The real library loses the same way (the n=30 sweep has us at
   0.98x/1.01x with one/two controls).
4. **Sampler fixed cost** — preprocess is now a single 1578–1713 GB/s pass, so
   what remains is ~110 µs of per-call host + launch time against the real
   library's ~70 µs. Invisible at n≥28, but it is the whole gap at n=24.
5. `apply_genperm` and `expect_dense` still put the lane on `threadIdx.x`
   instead of the groups-on-x/lanes-on-y mapping `apply_matrix_multi` uses.
   **Measured as not worth fixing:** the permutation rows are already
   1.02–1.03x of the real library, and the diagonal path (0.92–0.97x) is a
   different, already-coalesced kernel.
6. The reduction finalizers are an extra CuPy kernel launch each.
7. `apply_matrix_generic` (k ≥ 7) is deliberately naive — only reachable
   through caller-side gate fusion.

Out of scope on this box: **M4 (multi-GPU)**, which needs hardware this
single-A100 machine does not have.

---

# Running NVIDIA's benchmark suite on bluesv

Both modes of `cuquantum-benchmarks` 0.3.2 run on bluesv; measured results and
the ours-vs-real tables are in `docs/RESULTS_benchmarks_gpu.md`, and the integration
dossier (exact call sites, argument conventions, known 0.3.2 bugs) is
`NOTES_benchmarks.md`.

## `api` mode (plan section 6b / C2) — zero benchmark edits

`src/bluesv/shim/` shadows **only** `cuquantum.custatevec`, leaving the real
`cuquantum` package in place — `cuquantum.cudaDataType`, `ComputeType` and the
whole `cutensornet` tree are still needed for the suite to import at all
(`backends/backend_cutn.py` imports cuTensorNet at module scope).

```bash
cd <repo root containing pyproject.toml>
python -m bluesv.shim.bench api -v --benchmark apply_matrix \
    --precision single --nqubits 30 --ntargets 2 --cachedir /tmp/bench
```

Every argument is forwarded verbatim to the suite's own entry point; the
launcher only installs the shadow module first (it has to happen *before*
`cuquantum_benchmarks.benchmarks.apply_matrix` runs its module-scope
`from cuquantum import custatevec as cusv`). To drive the stock
`cuquantum-benchmarks` console script instead, call
`bluesv.shim.install_if_enabled()` from a `sitecustomize` module and set
`BLUESV_SHIM=1`.

The shim's whole job is argument marshalling: `targets`/`controls` arrive as
raw host `int32` pointers from one benchmark and as tuples from another;
matrices, permutations and diagonals may be host *or* device pointers
(`--location*`), so it probes with `cudaPointerGetAttributes` and wraps device
addresses as CuPy arrays.

Full sweep: `bash baselines/run_api_bluesv.sh` (mirrors
`baselines/run_api_baseline.sh` config for config, ~35 min), then
`python baselines/compare.py` (add `--key` for the headline rows). All 46
configs run; the joined ours-vs-real table is in `docs/RESULTS_benchmarks_gpu.md`.

## `circuit` mode (plan section 6a / C3) — one backend class

The suite has no plugin mechanism, so the backend has to be installed into the
package. `vendor/` is git-ignored, hence the canonical copy lives in
`src/bluesv/integration/` and a script performs the (idempotent, reversible) edit:

```bash
python -m bluesv.integration.install          # copy + register `cirq-bluesv`
python -m bluesv.integration.install --check
cuquantum-benchmarks circuit --frontend cirq --backend cirq-bluesv \
    --ngpus 1 --nqubits 20 --benchmark ghz --cachedir /tmp/bench
```

The name starts with `cirq` so that `run.py`'s hardcoded frontend↔backend rule
accepts it under the cirq frontend without patching `run.py`. The backend is a
thin adapter over `bluesv.cirqsim.CirqRunner`, which lowers each Cirq operation
to one `apply_matrix` call (controls extracted from `ControlledOperation`s so
they use our control path) and samples through the bluesv sampler. Fusion is the
caller's job in the cuStateVec model, so it lives here too: `CirqRunner` runs
`bluesv.fusion` over the lowered list, greedily fusing neighbours into dense
gates of at most `fusion_max_qubits` qubits (default 4, `BLUESV_FUSION` on the
backend, `0` disables) — 2.4–9× fewer calls on the suite's workloads. See
`docs/decisions/0002-cirq-gate-fusion.md`.

Endianness is the thing to get right, and it is pinned by
`src/bluesv/tests/test_cirqsim.py`, which compares full state vectors against
`cirq.Simulator`: Cirq qubit `i` maps to state-vector index bit `i`, but
`cirq.unitary(op)` puts `op.qubits[0]` in the *most* significant matrix index
bit while bluesv's `targets[0]` is the *least* significant one — so `targets`
is `op.qubits` reversed.

## Notes for the benchmark shim (plan section 6b)

* `get_version()` returns `1600`; `get_default_workspace_size()` returns
  `18874368`, the same as the real library on this box.
* The `api` benchmarks only need `create`, `destroy`, `set_stream`,
  `get_version`, `apply_matrix(+_get_workspace_size)`,
  `apply_generalized_permutation_matrix(+_get_workspace_size)` and the sampler
  quintet — all present with matching argument order.
* Enums live in `bluesv.ref.enums` (`MatrixLayout.COL = 0 / ROW = 1`,
  `ComputeType.COMPUTE_32F = 4 / COMPUTE_64F = 16`, `SamplerOutput`,
  `Pauli`, `CollapseOp`), values verified against 1.6.0.
* `sampler_create` returns `(sampler, extra_workspace_size)` as a tuple, like
  the cuquantum Python binding, not via an out-parameter.
* Matrices may be passed as a host pointer, a NumPy array or a CuPy array.
  A **device** matrix pointer must be passed as a CuPy array — a bare int is
  always read as host memory (there is no `cudaPointerGetAttributes` probe).
  That is the one place the shim will need an adapter.
* Everything runs on the stream bound with `set_stream`; calls are
  asynchronous with respect to the host except where a result is returned
  (`abs2sum*`, `measure*`, `compute_expectation*`, `sampler_sample`).
