# NOTES: NVIDIA benchmark suite — integration dossier for `bluesv`

Companion to `docs/decisions/0001-custatevec-from-scratch.md` (§2 C2/C3, §6, §8). Everything below was
read off the *installed* package on this machine, not from memory. All `file:line`
citations are relative to the installed package root:

```
$PKG = <bluesv>/vendor/cuQuantum/benchmarks/cuquantum_benchmarks/
```

## 0. How the suite was installed (and why this version)

`cuquantum-benchmarks` **is not on PyPI** (`pip install cuquantum-benchmarks` →
`No matching distribution found`; `https://pypi.org/simple/cuquantum-benchmarks/` → 404,
same for `nv-quantum-benchmarks`). It ships only inside the `NVIDIA/cuQuantum` GitHub
repo, under `benchmarks/`. Installed from source:

```bash
mkdir -p <bluesv>/vendor && cd <bluesv>/vendor
git clone --filter=blob:none --no-checkout https://github.com/NVIDIA/cuQuantum.git
cd cuQuantum
git checkout v24.08.0 -- benchmarks      # match cuquantum-python 24.08.0 on this box
pip install -e ./benchmarks              # -> console script ~/.local/bin/cuquantum-benchmarks
```

* Installed version: **`cuquantum_benchmarks` 0.3.2** (`$PKG/__init__.py:5`), i.e. the
  snapshot shipped with cuQuantum **v24.08.0**.
* The repo's `main` tip carries `benchmarks-v0.6.1` (package renamed
  `nv_quantum_benchmarks`), which requires `cuquantum-python>=25.06` and imports
  `cuquantum.bindings.custatevec`. **We are on the 24.08 stack, so we use 0.3.2, which
  imports `cuquantum.custatevec` instead.** This differs from PLAN §6b — see §A below.
* `vendor/` is git-ignored (`vendor/.gitignore` ignores everything but itself). Vendored
  sources are never committed; re-run the recipe above to reproduce.
* Deps were already satisfied (`psutil`, `scipy`, `networkx`, `nvtx`). Note
  `benchmarks/setup.py` only adds a `cuquantum-python>=23.3` requirement
  **if `importlib.util.find_spec('cuquantum') is None`** — see §D.

Environment used for the baseline: NVIDIA **A100 80GB PCIe** (108 SMs, 1410 MHz, theoretical
peak HBM2e bandwidth **1935 GB/s**), AMD EPYC 7V13, driver 550.163.01 / CUDA runtime 12.9,
cupy 13.6.0, cuquantum-python 24.08.0, `custatevec.get_version() == 1600`.

---

## A. The exact cuStateVec surface the `api`-mode benchmarks touch

**Module path (0.3.2): `cuquantum.custatevec`**, imported as
`from cuquantum import custatevec as cusv` at
`$PKG/benchmarks/apply_matrix.py:11`, `$PKG/benchmarks/apply_gen_perm_matrix.py:11`,
`$PKG/benchmarks/cusv_sampler.py:11`.
A 4th use site is `$PKG/run_interface.py:618` (`from cuquantum import custatevec as lib`,
then `lib.get_version()` at line 630) — used to stamp the JSON record.

> PLAN §6b says the shim must shadow `cuquantum.bindings.custatevec`. That is true only
> for benchmarks ≥0.5/cuquantum-python ≥25.06. **For our pinned 0.3.2 stack the shim must
> shadow `cuquantum.custatevec` (and the top-level `cuquantum` names in §D).**

### A.1 Functions (the whole `api`-mode ABI)

| function | called at | signature *as used* |
|---|---|---|
| `create()` | apply_matrix.py:79, apply_gen_perm_matrix.py:54, cusv_sampler.py:54 | `handle = cusv.create()` → `intptr_t` |
| `destroy(handle)` | apply_matrix.py:125, apply_gen_perm_matrix.py:139, cusv_sampler.py:97 | |
| `set_stream(handle, stream_ptr)` | apply_matrix.py:81, apply_gen_perm_matrix.py:56, cusv_sampler.py:56 | `stream.ptr` from `cp.cuda.Stream()` |
| `get_version()` | run_interface.py:630 | → `size_t` (real lib returns `1600`) |
| `apply_matrix_get_workspace_size(...)` | apply_matrix.py:84-88 | `(handle, sv_data_type, n_index_bits, matrix_ptr, matrix_data_type, layout, adjoint, n_targets, n_controls, compute_type)` → `size_t` |
| `apply_matrix(...)` | apply_matrix.py:99-106,119 | `(handle, sv_ptr, sv_data_type, n_index_bits, matrix_ptr, matrix_data_type, layout, adjoint, targets, n_targets, controls, control_bit_values, n_controls, compute_type, extra_workspace, extra_workspace_size)` |
| `apply_generalized_permutation_matrix_get_workspace_size(...)` | apply_gen_perm_matrix.py:113-115 | `(handle, sv_data_type, n_index_bits, permutation, diagonals, diagonals_data_type, targets, n_targets, n_controls)` → `size_t` |
| `apply_generalized_permutation_matrix(...)` | apply_gen_perm_matrix.py:128-136 | `(handle, sv_ptr, sv_data_type, n_index_bits, permutation, diagonals, diagonals_data_type, adjoint, targets, n_targets, controls, control_bit_values, n_controls, extra_workspace, extra_workspace_size)` |
| `sampler_create(...)` | cusv_sampler.py:59-60 | `(handle, sv_ptr, sv_data_type, n_index_bits, n_max_shots)` → **tuple** `(sampler, extra_workspace_size)` — note: no separate workspace query |
| `sampler_preprocess(...)` | cusv_sampler.py:71-78 | `(handle, sampler, extra_workspace, extra_workspace_size)` |
| `sampler_sample(...)` | cusv_sampler.py:82-92 | `(handle, sampler, bit_strings_ptr, bit_ordering, bit_string_len, randnums_ptr, n_shots, output)` |
| `sampler_destroy(sampler)` | cusv_sampler.py:96 | |

### A.2 Enums / attributes

| symbol | used at | values in the real lib |
|---|---|---|
| `cusv.MatrixLayout.ROW` / `.COL` | apply_matrix.py:42 | `ROW = 1`, `COL = 0` |
| `cusv.SamplerOutput.RANDNUM_ORDER` / `.ASCENDING_ORDER` | cusv_sampler.py:87 | `RANDNUM_ORDER = 0`, `ASCENDING_ORDER = 1` |

Two enums come from the **top-level** `cuquantum` package, not `custatevec`
(`$PKG/_utils.py:24`, mapped at `$PKG/_utils.py:64-79`):

| symbol | value |
|---|---|
| `cuquantum.cudaDataType.CUDA_C_32F` | `4` |
| `cuquantum.cudaDataType.CUDA_C_64F` | `5` |
| `cuquantum.ComputeType.COMPUTE_32F` | `4` |
| `cuquantum.ComputeType.COMPUTE_64F` | `16` |

(PLAN §6c guessed `COMPUTE_32F = 1<<2`, `COMPUTE_64F = 1<<4` — confirmed: 4 and 16.)

### A.3 Argument-marshalling gotchas the shim must reproduce

The benchmarks are inconsistent about pointers vs sequences, and the real cython binding
accepts **both**. A shim must too:

* `apply_matrix`: `targets`/`controls` are passed as **raw host `int` pointers**
  (`np.asarray(..., np.int32).ctypes.data`, apply_matrix.py:51-54) — "passing data ptr is
  slightly faster" (comment at line 50). `control_bit_values` is passed as the literal
  `0` (a NULL pointer, meaning "all controls are 1"; TODO in the source at line 103).
* `apply_generalized_permutation_matrix`: `targets`/`controls` are passed as **Python
  tuples** (apply_gen_perm_matrix.py:130-131), while `permutation` and `diagonals` are
  **`int` pointers** (`0` when absent, lines 79/106). `diagonals` may be `float32`- or
  `float64`-*complex* independently of the SV precision (`--precision-diag`).
* `sampler_sample`: `bit_ordering` is a **tuple**, `bit_strings`/`randnums` are host
  `int` pointers (cusv_sampler.py:85-86). `bit_strings` is `np.int64`, `randnums` is
  `np.float64` — both **host** arrays.
* The state vector is always device-resident (`cp.ones(...)`, apply_matrix.py:57); the
  gate matrix may be host or device (`--location`, apply_matrix.py:64-71).
* `adjoint` is passed as `int(args["adjoint"])` (run_interface.py:477), i.e. 0/1.
* Workspace: the benchmark allocates `cp.cuda.memory.alloc(workspace_size)` only when
  `workspace_size > 0`, otherwise passes `workspace_ptr = 0` (apply_matrix.py:93-97).
  Returning `0` from the `*_get_workspace_size` calls is therefore a legal shim answer.
* **On the real lib `workspace_size == 0` for `apply_matrix` up to 5 targets and for
  `apply_generalized_permutation_matrix` at every size tested**; `apply_matrix` flips to
  ~32 MiB (C64) / ~64 MiB (C128) at 6 targets, and `sampler_create` always returns a
  nonzero size. Measured values are tabulated in §E as fixtures for PLAN §9.

---

## B. How timing and bandwidth are computed (fair-comparison rules)

### B.1 Timing

* Default path: `cupyx.profiler.benchmark(func, args, n_warmup=nwarmups, n_repeat=nrepeats)`
  (apply_matrix.py:119-122, apply_gen_perm_matrix.py:133-136, cusv_sampler.py:75/89).
  Defaults `--nwarmups 3 --nrepeats 10` (`$PKG/run.py:151-152`).
* Everything runs inside a **non-default CuPy stream** (`with stream:`), bound to the
  handle with `set_stream` — a shim that ignores the stream will still "work" but will be
  timed unfairly (the GPU events are recorded on that stream).
* Reported numbers (`$PKG/_utils.py:390-403`, printed by `report()` at `_utils.py:371,381`):
  * `cpu_time = np.average(result.cpu_times)` — pure launch/host overhead
    (apply_matrix.py:130). At 30 qubits this is ~8 µs vs ~10 ms on the GPU, i.e. it
    measures the *async launch*, not the kernel.
  * `gpu_time = np.average(result.gpu_times[0])` — CUDA-event elapsed time (line 131).
* `cusv_sampler` reports **sums**: `cpu_time`/`gpu_time` are
  `avg(sampler_preprocess) + avg(sampler_sample)` (cusv_sampler.py:99-100). The two phases
  are benchmarked separately but only the sum is saved; per-phase numbers appear only in
  the `-v` debug log (`logger.debug(str(result1))`, lines 79/93).
* Every call is wrapped in an NVTX range named after the API
  (`wrap_with_nvtx`, `_utils.py:34-40`) → Nsight Systems ranges `apply_matrix`,
  `apply_generalized_permutation_matrix`, `sampler_preprocess`, `sampler_sample`.

### B.2 Bandwidth

**Not stored in the JSON.** It is only emitted as a DEBUG log line, so you must pass
`-v`:

```
apply_matrix.py:132-133      mem_access = 2**(n_qubits - n_controls) * 2 * itemsize(dtype_sv)
apply_gen_perm_matrix.py:144 memory_footprint = <same formula>
                             effective bandwidth = mem_access / gpu_time * 1e-9  (GB/s)
```

`itemsize` is that of the **complex** SV dtype: 8 B (`complex64`) / 16 B (`complex128`).
The factor 2 is read+write of the full touched volume; the `-n_controls` term encodes
that a control halves the touched volume (confirming NVIDIA skips non-matching indices —
PLAN §4). Note the formula is **independent of `n_targets`**, so "GB/s vs ntargets" is
really "1/time vs ntargets". `cusv_sampler` has **no** bandwidth line at all.

### B.3 `--flush-cache`

`apply_matrix` only (`run.py:197`; the flag is threaded through as `flush_l2`,
run_interface.py:481). When set (apply_matrix.py:108-117) the suite swaps
`cupyx.profiler.benchmark` for its own `benchmark_with_prerun` (`_utils.py:468-513`),
which runs `pre_run()` before **each** timed repeat. `pre_run` is
`L2flush.flush()` (`_utils.py:449-464`): allocate a buffer of exactly
`cp.cuda.Device().attributes['L2CacheSize']` bytes once, then `memset_async(0, l2_size)`
each iteration (a port of NVBench's `l2flush.cuh`).

Caveats for fair comparison:
* The flush `memset` is issued on the same stream but **is not excluded from the timed
  window's start** — `e1.record()` happens after `pre_run` returns on the host, but the
  memset is async and can still be in flight, so flush-cache numbers are slightly
  pessimistic *and* noisier. Compare bluesv-vs-cuStateVec only within the same mode.
* `benchmark_with_prerun` warms up **without** the pre_run (`_utils.py:487-488`).
* At 30 qubits (8/16 GB SV vs 40 MB L2) the flag changes little; it matters at small
  qubit counts.

---

## C. Adding a custom circuit backend (route §6a, for C3)

There is **no plugin/entry-point mechanism**; you edit the installed package.

1. **Subclass `Backend`** — `$PKG/backends/backend.py:5-17`:
   ```python
   class Backend:
       def __init__(self, ngpus, ncpu_threads, precision, *args, **kwargs): ...
       def preprocess_circuit(self, circuit, *args, **kwargs) -> dict: return {}
       def pre_run(self, circuit, *args, **kwargs): pass
       def run(self, circuit, nshots) -> dict: ...
   ```
   Contract enforced by the runner (`$PKG/run_interface.py`):
   * `__init__` is called by `createBackend` (`backends/__init__.py:33-34`) from
     `run_interface.py:267-282` with `ngpus, ncputhreads, precision` positionally **plus**
     the kwargs `nqubits`, `nfused`, `nhypersamples`, and all five `cusvaer_*` options.
     Backends `kwargs.pop()` what they need and ignore the rest
     (cf. backend_qsim.py:18-26). **Do not** use `**kwargs`-strictness.
   * **`self.version` must be set in `__init__`** — read unconditionally at
     `run_interface.py:284` and recorded into the JSON at `run_interface.py:373`.
   * `preprocess_circuit(circuit, circuit_filename=..., target=..., pauli=...)` is called
     once, outside the timed loop (`run_interface.py:301-306`); its returned dict is
     merged into `benchmark_data` (lines 308-309). Convention: report a
     transpile/compile time, e.g. `{'transpile': t}` (backend_qiskit.py:52-61).
   * `pre_run(circuit, nshots=nshots)` runs before **every** warmup and every timed repeat
     (`run_interface.py:157,163`) and is **outside** the timer — use it to reset state.
   * `run(circuit, nshots)` must return
     `{'results': ..., 'post_results': ..., 'run_data': {}}`
     (`run_interface.py:182-187`). `run_data` keys are merged into the JSON record.
     `post_results` is fed to `benchmark_object.postProcess(nqubits, post_results)`
     (`run_interface.py:190`), which is timed separately as `post_time`.
     For **`simon`** — the only implicit correctness check (PLAN §2 C3) —
     `post_results` must be an `np.array` of per-shot **bit-character lists**
     (shape `(nshots, nqubits)`), matching the Qiskit backend's
     `np.array([list(s) for s in results.result().get_memory()])`
     (backend_qiskit.py:74-76); `Simon.postProcess` (`benchmarks/simon.py:150-165`) loops
     `results[i*(n-1):(i+1)*(n-1)]` through Gaussian elimination and **hangs/IndexErrors
     if the bitstrings are wrong**, so it is a genuine end-to-end gate.
     Returning `None` makes `postProcess` return `False` (simon.py:151) and the runner
     silently skips post-timing (`run_interface.py:325`).
2. **Register it** — `$PKG/backends/__init__.py`: add the import next to lines 5-10 and an
   entry in the `backends` dict (lines 13-30). The dict keys are exactly the
   `--backend` argparse choices (`run.py:90`, via `backend_names` at `run.py:28`).
3. **Add a default config** — `$PKG/config.py`, the `backends` dict (line 87 onward; e.g.
   `qsim-cusv` at config.py:178-186). **Mandatory**: `run.py:309` does
   `config = backend_config[args.backend]` and `run_interface.py:37-49` pulls
   `nshots, nfused, ngpus, ncputhreads, precision` from `config['config']` whenever the
   corresponding CLI flag is `None`. A missing entry is an immediate `KeyError`.
   Also add `nhypersamples` only if you want it; it is always passed on the CLI (default 32).
4. **Name it to satisfy the hardcoded frontend↔backend rule** — `$PKG/run.py:311-316`:
   ```python
   if ((frontend == 'cirq'      and backend not in (*startswith('cirq'), 'cutn', *startswith('qsim')))
    or (frontend == 'qiskit'    and backend not in ('cutn', *startswith('qiskit'), *[k for k in backends if 'aer' in k]))
    or (frontend == 'naive'     and backend != 'naive')
    or (frontend == 'pennylane' and not backend.startswith('pennylane'))
    or (frontend == 'qulacs'    and not backend.startswith('qulacs'))):
       raise ValueError(...)
   ```
   So, without patching `run.py`:
   * to ride the **cirq** frontend, name the backend `cirq…` or `qsim…`
     (e.g. `qsim-bluesv`);
   * to ride the **qiskit** frontend, the name must merely **contain** `aer`
     (substring, not prefix) or start with `qiskit` (e.g. `bluesv-aer` or
     `qiskit-bluesv`).
   `'naive'` is dead in 0.3.2 (not in `frontends`, `$PKG/frontends/__init__.py:11-16`).
5. Extra guard: `run.py:317-326` **rejects** `--cusvaer-global-index-bits` /
   `--cusvaer-p2p-device-bits` for any backend that is not literally `cusvaer`, and
   *requires* them for `cusvaer`. A backend named `*cusvaer*` (but not equal) is fine.

---

## D. What makes the `cuquantum` import requirement "satisfied" (shimming)

* **Install time**: `benchmarks/setup.py` runs
  `if importlib.util.find_spec('cuquantum') is None: install_requires.append("cuquantum-python>=23.3")`.
  So *any* importable top-level `cuquantum` module (including our shim) suppresses the
  dependency — no pin is enforced at install time. (The current tip, 0.6.x, uses
  `cuquantum-python>=25.06` and the `cuquantum.bindings.*` namespace.)
* **Run time** — the requirement is much broader than `custatevec`, because
  `run.py:10` imports `.backends`, whose `__init__.py:6` imports `backend_cutn`, which
  imports cuTensorNet unconditionally. To run *anything*, these must all import:
  | import | site |
  |---|---|
  | `from cuquantum import cudaDataType, ComputeType` | `_utils.py:24` |
  | `from cuquantum.cutensornet._internal.einsum_parser import create_size_dict` | `_utils.py:25` |
  | `from cuquantum import contract, contract_path, CircuitToEinsum` | `backends/backend_cutn.py:12` |
  | `from cuquantum import cutensornet as cutn` | `backends/backend_cutn.py:13` |
  | `from cuquantum import custatevec as cusv` | the three api benchmarks (§A) |
  | `from cuquantum import __version__` | `run_interface.py:613` |
  | `import cupy as cp` (unconditional, everywhere) | `_utils.py:21`, `run_interface.py:13` |
* **Practical consequence for our shim:** do **not** replace the whole `cuquantum`
  package. Keep real `cuquantum` installed and shadow only the submodule, e.g.
  1. `import cuquantum; cuquantum.custatevec = bluesv.cusv_shim` +
     `sys.modules['cuquantum.custatevec'] = bluesv.cusv_shim`, injected via a
     `.pth`/`sitecustomize.py` or a `CUQUANTUM_*`-free wrapper script; or
  2. `PYTHONPATH`-prepend a package directory containing only
     `cuquantum/custatevec/__init__.py` — **this breaks** because it also shadows
     `cuquantum.cutensornet`. Option 1 is the safe one.
  The shim must expose `__version__` on `cuquantum` (used in the JSON record,
  run_interface.py:613) and `get_version()` on the shim module (line 630).
* Nothing in `api` mode ever validates results — it is performance-only (PLAN §1.3
  confirmed): the benchmarks never read back the state vector or the sampled bitstrings.

---

## E. Baseline: real cuStateVec on A100 80GB PCIe

Reproduce with `bash baselines/run_api_baseline.sh`; raw JSON in
`baselines/api/data/{apply_matrix,apply_generalized_permutation_matrix,cusv_sampler}.json`,
verbose logs (incl. the `effective bandwidth` DEBUG lines) in `baselines/logs/`,
regenerate the table with `python baselines/summarize.py`.

Config: cuquantum-python 24.08.0, `custatevec` lib version 1600, nwarmups 3, nrepeats 10,
`--nqubits 30` for the gate APIs (8 GiB SV single / 16 GiB double).
**A100 80GB PCIe theoretical peak = 1935 GB/s**; % of peak = GB/s ÷ 1935.

| benchmark | precision | nqubits | ntargets | targets | ncontrols | CPU t (s) | GPU t (s) | GB/s | % peak | options |
|---|---|---|---|---|---|---|---|---|---|---|
| apply_generalized_permutation_matrix | double | 30 | 1 | 0 | 0 | 1.750e-05 | 0.021225 | 1619 | 84% | diag=True@host, perm=False, adjoint=False |
| apply_generalized_permutation_matrix | double | 30 | 2 | 0..1 | 0 | 1.966e-05 | 0.021218 | 1619 | 84% | diag=True@host, perm=False, adjoint=False |
| apply_generalized_permutation_matrix | double | 30 | 3 | 0..2 | 0 | 1.956e-05 | 0.021222 | 1619 | 84% | diag=True@host, perm=False, adjoint=False |
| apply_generalized_permutation_matrix | double | 30 | 4 | 0..3 | 0 | 2.668e-05 | 0.021233 | 1618 | 84% | diag=True@host, perm=False, adjoint=False |
| apply_generalized_permutation_matrix | double | 30 | 5 | 0..4 | 0 | 1.839e-05 | 0.021212 | 1620 | 84% | diag=True@host, perm=False, adjoint=False |
| apply_generalized_permutation_matrix | single | 30 | 1 | 0 | 0 | 2.021e-05 | 0.010590 | 1622 | 84% | diag=True@host, perm=False, adjoint=False |
| apply_generalized_permutation_matrix | single | 30 | 2 | 0..1 | 0 | 1.741e-05 | 0.010510 | 1635 | 84% | diag=True@host, perm=False, adjoint=False |
| apply_generalized_permutation_matrix | single | 30 | 3 | 0..2 | 0 | 2.460e-05 | 0.011329 | 1516 | 78% | diag=False@host, perm=True, adjoint=False |
| apply_generalized_permutation_matrix | single | 30 | 3 | 0..2 | 0 | 1.728e-05 | 0.010519 | 1633 | 84% | diag=True@host, perm=False, adjoint=False |
| apply_generalized_permutation_matrix | single | 30 | 3 | 0..2 | 0 | 2.035e-05 | 0.011388 | 1509 | 78% | diag=True@host, perm=True, adjoint=False |
| apply_generalized_permutation_matrix | single | 30 | 4 | 0..3 | 0 | 1.954e-05 | 0.010534 | 1631 | 84% | diag=True@host, perm=False, adjoint=False |
| apply_generalized_permutation_matrix | single | 30 | 5 | 0..4 | 0 | 1.786e-05 | 0.010541 | 1630 | 84% | diag=True@host, perm=False, adjoint=False |
| apply_matrix | double | 30 | 1 | 0 | 0 | 8.721e-06 | 0.021409 | 1605 | 83% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | double | 30 | 1 | 0 | 0 | 8.196e-06 | 0.021400 | 1606 | 83% | layout=row, adjoint=False, mat@host, flush=True |
| apply_matrix | double | 30 | 2 | 0..1 | 0 | 9.221e-06 | 0.021208 | 1620 | 84% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | double | 30 | 2 | 0..1 | 0 | 8.537e-06 | 0.021211 | 1620 | 84% | layout=row, adjoint=False, mat@host, flush=True |
| apply_matrix | double | 30 | 3 | 0..2 | 0 | 9.200e-06 | 0.021313 | 1612 | 83% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | double | 30 | 4 | 0..3 | 0 | 1.360e-05 | 0.023277 | 1476 | 76% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | double | 30 | 5 | 0..4 | 0 | 2.447e-05 | 0.022554 | 1523 | 79% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | double | 30 | 5 | 25..29 | 0 | 1.505e-05 | 0.022071 | 1557 | 80% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | double | 30 | 6 | 0..5 | 0 | 3.276e-02 | 0.097803 | 351 | 18% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | single | 30 | 1 | 0 | 0 | 8.450e-06 | 0.010606 | 1620 | 84% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | single | 30 | 1 | 0 | 0 | 7.262e-06 | 0.010599 | 1621 | 84% | layout=row, adjoint=False, mat@host, flush=True |
| apply_matrix | single | 30 | 2 | 0..1 | 0 | 8.632e-06 | 0.010847 | 1584 | 82% | layout=column, adjoint=True, mat@host, flush=False |
| apply_matrix | single | 30 | 2 | 0..1 | 0 | 8.039e-06 | 0.010816 | 1588 | 82% | layout=row, adjoint=False, mat@device, flush=False |
| apply_matrix | single | 30 | 2 | 0..1 | 0 | 8.997e-06 | 0.010846 | 1584 | 82% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | single | 30 | 2 | 0..1 | 1 | 7.275e-06 | 0.008141 | 1055 | 55% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | single | 30 | 2 | 0..1 | 2 | 7.567e-06 | 0.004876 | 881 | 46% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | single | 30 | 2 | 0..1 | 0 | 7.357e-06 | 0.010836 | 1585 | 82% | layout=row, adjoint=False, mat@host, flush=True |
| apply_matrix | single | 30 | 3 | 0..2 | 0 | 8.183e-06 | 0.010732 | 1601 | 83% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | single | 30 | 4 | 0..3 | 0 | 1.058e-05 | 0.010677 | 1609 | 83% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | single | 30 | 5 | 0..4 | 0 | 2.872e-05 | 0.023850 | 720 | 37% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | single | 30 | 5 | 25..29 | 0 | 1.451e-05 | 0.018501 | 929 | 48% | layout=row, adjoint=False, mat@host, flush=False |
| apply_matrix | single | 30 | 6 | 0..5 | 0 | 2.020e-02 | 0.060288 | 285 | 15% | layout=row, adjoint=False, mat@host, flush=False |
| cusv_sampler | double | 24 | 0 | - | 0 | 8.885e-05 | 0.000255 | ~1051 | 54% | nshots=1024, bit_ordering_len=24, order=ascending |
| cusv_sampler | double | 28 | 0 | - | 0 | 9.117e-05 | 0.002479 | ~1733 | 90% | nshots=1024, bit_ordering_len=28, order=ascending |
| cusv_sampler | double | 30 | 0 | - | 0 | 9.802e-05 | 0.009591 | ~1791 | 93% | nshots=1024, bit_ordering_len=30, order=ascending |
| cusv_sampler | single | 24 | 0 | - | 0 | 8.686e-05 | 0.000182 | ~737 | 38% | nshots=1024, bit_ordering_len=24, order=ascending |
| cusv_sampler | single | 28 | 0 | - | 0 | 9.293e-05 | 0.001357 | ~1582 | 82% | nshots=1024, bit_ordering_len=28, order=ascending |
| cusv_sampler | single | 30 | 0 | - | 0 | 8.858e-05 | 0.005095 | ~1686 | 87% | nshots=1024, bit_ordering_len=10, order=random |
| cusv_sampler | single | 30 | 0 | - | 0 | 9.342e-05 | 0.005101 | ~1684 | 87% | nshots=1024, bit_ordering_len=30, order=ascending |

Highlights / calibration for PLAN C4 ("≥70 % of peak on 1–4 targets"):

* **1–4 targets are cleanly bandwidth-bound**: 1584–1635 GB/s = **82–84 % of peak**, in
  both precisions and for both `apply_matrix` and the pure-diagonal
  `apply_generalized_permutation_matrix`. This matches the paper's 78–83 % A100 claim.
  So **C4's 70 % target is realistic for k ≤ 4 and is what "parity" means here.**
* **`ntargets = 5`, single precision, is a cliff on A100**: 720 GB/s (37 % of peak) with
  targets 0–4, 929 GB/s (48 %) with targets 25–29. Double precision does *not* fall off
  (1523 GB/s). Real cuStateVec is *not* bandwidth-bound at k=5/C64 on A100 — do not use
  the paper's H100 "5 targets C64 still memory-bound" statement as an A100 target.
* **`ntargets = 6` switches to the extra-workspace path** (workspace query flips from 0
  to ~32 MiB C64 / ~64 MiB C128) and collapses to 285/351 GB/s (15–18 %). Also visible in
  the CPU time: 20–33 ms of *host* time per call (vs 8 µs) — a host-side matrix
  preparation step. Cheap win available for bluesv here.
* **Target-bit placement matters much less than expected** for the real library:
  targets 25–29 beat targets 0–4 by only 1.3× (C64) / 1.02× (C128).
* **Controls are penalised by the benchmark's own formula.** Uncontrolled 2-target C64 at
  n=30 takes 10.85 ms; with 1 control 8.14 ms, with 2 controls 4.88 ms — i.e. *not* the
  1/2 and 1/4 the `2**(n-ncontrols)` formula assumes, so reported GB/s drops to
  1055 / 881. Compare bluesv against cuStateVec at the **same ncontrols**, never across.
* **Diagonal (`--has-diag`) is flat in ntargets** (1618–1635 GB/s for k=1..5, both
  precisions) — confirms PLAN §4's "diagonal kernels run at ~constant speed".
  Adding a permutation costs ~8 % (1633 → 1509 GB/s at k=3).
* **`--flush-cache` is a no-op at n=30** (8 GiB SV vs 40 MiB L2): 1620 vs 1621 GB/s.
  Only use it for small-n comparisons.
* `cusv_sampler` gpu_time is `preprocess + sample`; it is dominated by the preprocess
  scan (a single pass over the SV) and reaches ~1686 GB/s C64 / 1791 GB/s C128 at n=30 if
  you charge it one read of the SV. At n=24 fixed overhead dominates (~180 µs). Sampling
  10 bits vs 30 bits, and RANDNUM vs ASCENDING order, made no measurable difference at
  1024 shots (5.095 vs 5.101 ms).

### Workspace-size fixtures (probed directly against the real lib, A100, n=30)

Useful golden values for PLAN §9 ("probe the workspace-size query and record sizes"):

| API | precision | ntargets | `*_get_workspace_size` |
|---|---|---|---|
| `apply_matrix` | single | 1–5 | `0` |
| `apply_matrix` | single | 6 | `33587200` (= 32 MiB + 32768) |
| `apply_matrix` | single | 7 | `33685504` (= 32 MiB + 131072) |
| `apply_matrix` | double | 1–5 | `0` |
| `apply_matrix` | double | 6 | `67174400` (= 64 MiB + 65536) |
| `apply_matrix` | double | 7 | `67371008` (= 64 MiB + 262144) |
| `apply_generalized_permutation_matrix` | both | 1–7 | `0` |

`sampler_create` returns a nonzero workspace size (independent of `n_max_shots` and of
precision), scaling as `2**(nqubits-7) + 128` bytes for n ≥ 20 — i.e. **one `double`
partial sum per 1024-amplitude block, plus a 128-byte header**, which corroborates the
block-scan design sketched in PLAN §5:

| nqubits | 16 | 20 | 24 | 28 | 30 |
|---|---|---|---|---|---|
| sampler workspace (B) | 524416 | 8320 | 131200 | 2097280 | 8388736 |

(n=16 is the outlier: `2**19 + 128`, i.e. one `double` per *amplitude* — a small-n path.)

---

## F. Circuit mode — proof it runs here

Circuit mode runs on this box. **Working command** (cirq frontend + qsim's cuStateVec
integration; the qsimcirq 0.15.0 here is the cuQuantum-Appliance build, so
`backend_qsim.py:70-71`'s appliance fallback is taken):

```bash
cd <bluesv>/baselines/circuit
~/.local/bin/cuquantum-benchmarks circuit \
    --frontend cirq --backend qsim-cusv --ngpus 1 \
    --nqubits 20 --benchmark qft --cachedir .
```

Output:

```
INFO  * Running qft with 1 GPUs, and 20 qubits [cirq-v1.4.1 | qsim-cusv-v0.15.0]:
INFO   - [CPU] Averaged elapsed time: 0.026246234 s
INFO   - [GPU] Averaged elapsed time: 0.026256390 s
INFO   - [GPU] GPU device name: NVIDIA A100 80GB PCIe
```

Artifacts: `baselines/circuit/circuits/qft_20_measure_v1.pickle` (cached gate sequence),
`baselines/circuit/data/qft.json`.

**`--frontend qiskit --backend aer-cusv` is broken in 0.3.2** — see §G.1.

---

## G. Gotchas collected while doing this

1. **`aer*` backends crash in 0.3.2**: `backends/backend_qiskit.py:47` calls
   `hasattr(qiskit_aer, "__version__")` but the module is never imported at module scope
   (only `import qiskit` at line 14; `qiskit_aer` is imported *locally* at line 85). Every
   `aer`/`aer-cuda`/`aer-cusv` run dies with
   `NameError: name 'qiskit_aer' is not defined` in `find_version` (reached from
   `Qiskit.__init__` line 40, before any GPU work). One-line fix in the vendored tree:
   add `import qiskit_aer` (guarded) at the top of `backend_qiskit.py`. Fixed upstream in
   later versions. Use `cirq` + `qsim-cusv` if you want an unpatched run.
2. **`--ntargets N --ncontrols M` is unusable**: `run_interface.py:455` and `:463-464`
   both expand to `range(...)`, so targets and controls overlap and
   `_utils.py:528` asserts `must be disjoint`. Always pass explicit
   `--targets 0,1 --controls 2,3`.
3. **Bandwidth is DEBUG-only** — pass `-v` or you get no GB/s at all, and it is *never*
   written to the JSON. Our harness should recompute it from `gpu_time` (formula in §B.2)
   so numbers are comparable across runs.
4. **Cache dir semantics**: `--cachedir DIR` writes `DIR/data/<benchmark>.json` (api) and
   additionally `DIR/circuits/` (circuit mode). Records are keyed by
   `sha256(str(tuple(sim_config.items())))` (`_utils.py:274-279`), so identical configs
   *overwrite* and any option change appends. Re-running the same config silently
   replaces the previous number — no averaging, no history.
5. **`cuquantum` is required for the whole suite, not just api mode** — `backend_cutn.py`
   imports cuTensorNet at import time of `backends/__init__.py`. A shim that only
   provides `custatevec` will fail at `run.py:10`. See §D.
6. **`cupy` is imported unconditionally** (`run_interface.py:13`, `_utils.py:21`), so the
   suite cannot run at all without a working CUDA/CuPy install — consistent with PLAN §8.
7. **Streams**: the timed call happens inside `with stream:` on a *non-default* stream
   bound via `set_stream`. A bluesv implementation that launches on the default stream
   would still produce a number, but the CUDA events would not bracket the work
   correctly. Honour `set_stream`.
8. **`benchmark_data` kwarg is accepted but unused** by all three api benchmarks
   (`apply_matrix.py:26`, `apply_gen_perm_matrix.py:28`, `cusv_sampler.py:24`) — nothing
   we add there will be recorded; only `cpu_time`/`gpu_time` and the config are.
9. **`pip install -e` here is a legacy (setup.py develop) editable install** — the
   package is imported straight out of `vendor/cuQuantum/benchmarks/`, so any patch we
   make (custom backend, `import qiskit_aer` fix) takes effect immediately but lives in
   an untracked directory. Keep such patches as a small `.patch` file under version
   control if they become load-bearing.
10. **Console script is at `~/.local/bin/cuquantum-benchmarks`** (user install; not on
    `PATH` by default in this container). `python -m cuquantum_benchmarks` works too.
11. **The editable install does not survive a container restart** — `~/.local/` is
    wiped, so `run_circuit.sh`'s `$CQB` vanishes while `vendor/cuQuantum/benchmarks/`
    (tracked) stays. No re-install is needed: the vendored tree is importable as-is,
    so recreate the console script as a two-line shim that puts it on `PYTHONPATH` and
    `exec python -m cuquantum_benchmarks "$@"`. Note `PYTHONPATH` in this container
    already carries `~/.local/lib/python/site-packages` and a `custom-lib` path
    (that is where `pytest` lives), so **append, never replace it** — `PYTHONPATH=.`
    alone makes `import pytest` fail.
12. **The suite hashes the hostname into `sim_config_hash`** (`run_env.hostname`, via
    `HashableDict.get_hash`), so a container restart makes every new record land under
    a *new* key instead of overwriting the old one. `compare_circuit.py` reports the
    fastest record per (benchmark, nqubits, backend), which then silently mixes
    sessions — and, since neither `BLUESV_FUSION` nor `BLUESV_COMMUTE` is in the hash,
    mixes fuser settings too. Prune stale records before reading a table.
