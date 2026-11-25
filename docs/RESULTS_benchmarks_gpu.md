# RESULTS: NVIDIA's benchmark suite running on `bluesv`

Evidence for plan success criteria **C2** (`api` mode), **C3** (`circuit` mode) and
**C4** (bandwidth), plus the M3 performance record. C1 (correctness) lives in the
test suite; the project-wide verdict is the "Project status" table below.
Companions: `docs/decisions/0001-custatevec-from-scratch.md` (what C2/C3 mean), `NOTES_benchmarks.md`
(how the suite works, and the real-cuStateVec baseline it is compared against),
`README.md` (how to reproduce).

**Machine:** NVIDIA A100 80GB PCIe (108 SMs, theoretical HBM2e peak **1935 GB/s**),
AMD EPYC 7V13, driver 550.163.01 / CUDA runtime 12.9, cupy 13.6.0,
cuquantum-python 24.08.0, `cuquantum_benchmarks` **0.3.2**, cirq 1.4.1,
qsimcirq 0.15.0 (cuQuantum Appliance build).
Suite defaults throughout: `--nwarmups 3 --nrepeats 10`.

---

## Project status

Milestones **M0–M3 are complete**; all four plan success criteria are met.

| | criterion | verdict and evidence |
|---|---|---|
| **C1** | correctness — differential agreement with real cuStateVec / the NumPy model over every implemented API, both precisions, 1–6 targets, controls/anti-controls, adjoint, both layouts | **met** — `python -m pytest bluesv/tests -q`: **1629 passed**, 0 skipped, 0 xfail; the `real` fixture is parametrized over *two* backends, so every case is a three-way `bluesv.ref` / cuStateVec / `bluesv.gpu` agreement check |
| **C2** | `api` mode runs unmodified against our library and reports sane bandwidth | **met** — all **46 configs** of `baselines/run_api_bluesv.sh` run through `bluesv/shim/` with **zero edits to the benchmark package**, at 0.44–1.10x of real cuStateVec (41-row joined table below); most rows are 0.9–1.1x |
| **C3** | one circuit backend runs all 9 workloads end to end and `simon`'s post-processing succeeds | **met** — `cirq-bluesv` runs qft, iqft, ghz, simon, hidden_shift, qaoa, qpe, quantum_volume, random at 20 qubits; `simon` **passes** its null-space gate (and is the only GPU backend in this 0.3.2 tree that reaches it at all) |
| **C4** | ≥ 70 % of peak memory bandwidth on `apply_matrix` for 1–4 targets at the largest qubit count that fits | **met** — at n=30 (8 GiB C64 / 16 GiB C128), k=1..4: **84 %, 80 %, 82 %, 78 %** of the A100's 1935 GB/s in single precision and **81 %, 83 %, 83 %, 78 %** in double, i.e. 0.93–1.03x of the real library. Confirmed on a *real* workload too: 6705 unfused calls of a p=5 n=30 QAOA run at **1590 GB/s vs cuStateVec's 1605 on the identical op list (1.01x)**, re-measured at HEAD `a7a8280` on 2026-10-14 |

**M4 (multi-GPU) remains out of scope**, as the plan states: this box has a
single A100, so `SwapIndexBits` / `MultiDeviceSwapIndexBits`, the
Communicator / DistIndexBitSwapScheduler / SVSwapWorker trio and the
distributed measurement glue have nothing to run on. Plan §6c (an ABI-clone
`libcustatevec.so`) is likewise untouched — the Python-level shim is what C2
needs.

> **Caveat on the JSON records.** `bluesv.gpu.get_version()` deliberately returns
> `1600`, the same as the real library, so the `lib_ver` field the suite stamps into
> the api-mode JSON *cannot* be used to tell a bluesv run from a cuStateVec run.
> The two sweeps are kept apart by writing to different cache directories
> (`baselines/api/` vs `baselines/bluesv_api/`), which is also what makes the
> config hashes line up one-for-one in `compare.py`.

---

## C2 — `api` mode, unmodified benchmarks, bluesv underneath

### How

The three api benchmarks do `from cuquantum import custatevec as cusv` at module
scope (`benchmarks/apply_matrix.py:11` and friends). `bluesv/shim/` shadows **only
that submodule** — the real `cuquantum` package stays in place, because
`cuquantum.cudaDataType` / `ComputeType` and the whole `cutensornet` tree are
needed for `cuquantum_benchmarks.backends` to import at all. **Zero edits to the
benchmark package.**

```bash
python -m bluesv.shim.bench api -v --benchmark apply_matrix \
    --precision single --nqubits 30 --ntargets 2 --cachedir /tmp/bench
```

The launcher installs the shadow into `sys.modules['cuquantum.custatevec']` *and*
as the `cuquantum.custatevec` attribute (the benchmarks use the `from ... import`
form) before importing the suite, then hands `argv` to the suite's own `run()`.
`BLUESV_SHIM=1` + `bluesv.shim.install_if_enabled()` from a `sitecustomize`
module is the equivalent hook for the stock console script.

The shim itself is pure argument marshalling — the benchmarks are inconsistent
about pointers vs sequences and about host vs device residency, and the real
cython binding accepts all of it (NOTES §A.3):

| argument | as passed by the benchmark | what the shim does |
|---|---|---|
| `targets` / `controls` (`apply_matrix`) | raw host `int32` pointer | `ctypes` view → Python list |
| `targets` / `controls` (gen-perm) | Python tuple | passed through |
| `control_bit_values` | literal `0` (NULL = all controls are 1) | `[]`, which bluesv reads as all-ones |
| gate matrix | host **or** device pointer (`--location`) | `cudaPointerGetAttributes` probe; device → CuPy array |
| `permutation` / `diagonals` | host **or** device pointer, or `0` | same probe; `0` → `None` |
| `bit_strings` / `randnums` | raw host pointers | `ctypes` views |

Marshalling is regression-tested against `bluesv.ref` in `bluesv/tests/test_shim.py`,
using exactly the call shapes the benchmarks use.

### Results — bluesv vs real cuStateVec, same configs, same formula

Both sweeps run the identical grid (`baselines/run_api_baseline.sh` vs
`baselines/run_api_bluesv.sh`), and bandwidth is recomputed for both from
`gpu_time` with the suite's own formula
(`2^(nqubits − ncontrols) · 2 · itemsize / gpu_time`), so the two columns are
computed identically rather than scraped from differently-versioned logs.

<!-- API_TABLE -->
| benchmark | prec | n | targets | nctrl | options | real GB/s | bluesv GB/s | ratio | real GPU t | bluesv GPU t |
|---|---|---|---|---|---|---|---|---|---|---|
| apply_generalized_permutation_matrix | double | 30 | 0 | 0 | diag=True@host, perm=False, adjoint=False | 1619 (84%) | 1576 (81%) | 0.97x | 0.021225 | 0.021797 |
| apply_generalized_permutation_matrix | double | 30 | 0..1 | 0 | diag=True@host, perm=False, adjoint=False | 1619 (84%) | 1575 (81%) | 0.97x | 0.021218 | 0.021809 |
| apply_generalized_permutation_matrix | double | 30 | 0..2 | 0 | diag=True@host, perm=False, adjoint=False | 1619 (84%) | 1575 (81%) | 0.97x | 0.021222 | 0.021812 |
| apply_generalized_permutation_matrix | double | 30 | 0..3 | 0 | diag=True@host, perm=False, adjoint=False | 1618 (84%) | 1576 (81%) | 0.97x | 0.021233 | 0.021807 |
| apply_generalized_permutation_matrix | double | 30 | 0..4 | 0 | diag=True@host, perm=False, adjoint=False | 1620 (84%) | 1573 (81%) | 0.97x | 0.021212 | 0.021840 |
| apply_generalized_permutation_matrix | single | 30 | 0 | 0 | diag=True@host, perm=False, adjoint=False | 1622 (84%) | 1514 (78%) | 0.93x | 0.010590 | 0.011344 |
| apply_generalized_permutation_matrix | single | 30 | 0..1 | 0 | diag=True@host, perm=False, adjoint=False | 1635 (84%) | 1510 (78%) | 0.92x | 0.010510 | 0.011375 |
| apply_generalized_permutation_matrix | single | 30 | 0..2 | 0 | diag=True@host, perm=False, adjoint=False | 1633 (84%) | 1509 (78%) | 0.92x | 0.010519 | 0.011384 |
| apply_generalized_permutation_matrix | single | 30 | 0..2 | 0 | diag=False@host, perm=True, adjoint=False | 1516 (78%) | 1558 (81%) | 1.03x | 0.011329 | 0.011028 |
| apply_generalized_permutation_matrix | single | 30 | 0..2 | 0 | diag=True@host, perm=True, adjoint=False | 1509 (78%) | 1547 (80%) | 1.03x | 0.011388 | 0.011106 |
| apply_generalized_permutation_matrix | single | 30 | 0..3 | 0 | diag=True@host, perm=False, adjoint=False | 1631 (84%) | 1509 (78%) | 0.93x | 0.010534 | 0.011381 |
| apply_generalized_permutation_matrix | single | 30 | 0..4 | 0 | diag=True@host, perm=False, adjoint=False | 1630 (84%) | 1506 (78%) | 0.92x | 0.010541 | 0.011408 |
| apply_matrix | double | 30 | 0 | 0 | layout=row, adjoint=False, mat@host, flush=False | 1605 (83%) | 1559 (81%) | 0.97x | 0.021409 | 0.022046 |
| apply_matrix | double | 30 | 0 | 0 | layout=row, adjoint=False, mat@host, flush=True | 1606 (83%) | 1560 (81%) | 0.97x | 0.021400 | 0.022024 |
| apply_matrix | double | 30 | 0..1 | 0 | layout=row, adjoint=False, mat@host, flush=False | 1620 (84%) | 1604 (83%) | 0.99x | 0.021208 | 0.021427 |
| apply_matrix | double | 30 | 0..1 | 0 | layout=row, adjoint=False, mat@host, flush=True | 1620 (84%) | 1605 (83%) | 0.99x | 0.021211 | 0.021405 |
| apply_matrix | double | 30 | 0..2 | 0 | layout=row, adjoint=False, mat@host, flush=False | 1612 (83%) | 1613 (83%) | 1.00x | 0.021313 | 0.021302 |
| apply_matrix | double | 30 | 0..3 | 0 | layout=row, adjoint=False, mat@host, flush=False | 1476 (76%) | 1515 (78%) | 1.03x | 0.023277 | 0.022678 |
| apply_matrix | double | 30 | 0..4 | 0 | layout=row, adjoint=False, mat@host, flush=False | 1523 (79%) | 780 (40%) | 0.51x | 0.022554 | 0.044065 |
| apply_matrix | double | 30 | 0..5 | 0 | layout=row, adjoint=False, mat@host, flush=False | 351 (18%) | 196 (10%) | 0.56x | 0.097803 | 0.175267 |
| apply_matrix | double | 30 | 25..29 | 0 | layout=row, adjoint=False, mat@host, flush=False | 1557 (80%) | 956 (49%) | 0.61x | 0.022071 | 0.035956 |
| apply_matrix | single | 30 | 0 | 0 | layout=row, adjoint=False, mat@host, flush=False | 1620 (84%) | 1616 (84%) | 1.00x | 0.010606 | 0.010629 |
| apply_matrix | single | 30 | 0 | 0 | layout=row, adjoint=False, mat@host, flush=True | 1621 (84%) | 1621 (84%) | 1.00x | 0.010599 | 0.010599 |
| apply_matrix | single | 30 | 0..1 | 0 | layout=row, adjoint=False, mat@host, flush=False | 1584 (82%) | 1554 (80%) | 0.98x | 0.010846 | 0.011054 |
| apply_matrix | single | 30 | 0..1 | 0 | layout=row, adjoint=False, mat@host, flush=True | 1585 (82%) | 1557 (80%) | 0.98x | 0.010836 | 0.011035 |
| apply_matrix | single | 30 | 0..1 | 0 | layout=row, adjoint=False, mat@device, flush=False | 1588 (82%) | 1552 (80%) | 0.98x | 0.010816 | 0.011067 |
| apply_matrix | single | 30 | 0..1 | 0 | layout=column, adjoint=True, mat@host, flush=False | 1584 (82%) | 1554 (80%) | 0.98x | 0.010847 | 0.011055 |
| apply_matrix | single | 30 | 0..1 | 1 | layout=row, adjoint=False, mat@host, flush=False | 1055 (55%) | 1037 (54%) | 0.98x | 0.008141 | 0.008280 |
| apply_matrix | single | 30 | 0..1 | 2 | layout=row, adjoint=False, mat@host, flush=False | 881 (46%) | 893 (46%) | 1.01x | 0.004876 | 0.004808 |
| apply_matrix | single | 30 | 0..2 | 0 | layout=row, adjoint=False, mat@host, flush=False | 1601 (83%) | 1580 (82%) | 0.99x | 0.010732 | 0.010875 |
| apply_matrix | single | 30 | 0..3 | 0 | layout=row, adjoint=False, mat@host, flush=False | 1609 (83%) | 1501 (78%) | 0.93x | 0.010677 | 0.011448 |
| apply_matrix | single | 30 | 0..4 | 0 | layout=row, adjoint=False, mat@host, flush=False | 720 (37%) | 795 (41%) | 1.10x | 0.023850 | 0.021600 |
| apply_matrix | single | 30 | 0..5 | 0 | layout=row, adjoint=False, mat@host, flush=False | 285 (15%) | 261 (13%) | 0.92x | 0.060288 | 0.065859 |
| apply_matrix | single | 30 | 25..29 | 0 | layout=row, adjoint=False, mat@host, flush=False | 929 (48%) | 991 (51%) | 1.07x | 0.018501 | 0.017327 |
| cusv_sampler | double | 24 | - | 0 | nshots=1024, bit_ordering_len=24, order=ascending | 1051 (54%) | 515 (27%) | 0.49x | 0.000255 | 0.000521 |
| cusv_sampler | double | 28 | - | 0 | nshots=1024, bit_ordering_len=28, order=ascending | 1733 (90%) | 1585 (82%) | 0.91x | 0.002479 | 0.002709 |
| cusv_sampler | double | 30 | - | 0 | nshots=1024, bit_ordering_len=30, order=ascending | 1791 (93%) | 1729 (89%) | 0.97x | 0.009591 | 0.009936 |
| cusv_sampler | single | 24 | - | 0 | nshots=1024, bit_ordering_len=24, order=ascending | 737 (38%) | 322 (17%) | 0.44x | 0.000182 | 0.000417 |
| cusv_sampler | single | 28 | - | 0 | nshots=1024, bit_ordering_len=28, order=ascending | 1582 (82%) | 1378 (71%) | 0.87x | 0.001357 | 0.001558 |
| cusv_sampler | single | 30 | - | 0 | nshots=1024, bit_ordering_len=30, order=ascending | 1684 (87%) | 1619 (84%) | 0.96x | 0.005101 | 0.005307 |
| cusv_sampler | single | 30 | - | 0 | nshots=1024, bit_ordering_len=10, order=random | 1686 (87%) | 1639 (85%) | 0.97x | 0.005095 | 0.005240 |

Full table (all 46 configs, including the flush-cache, adjoint/column-layout,
device-matrix, permutation and sampler variants): `python baselines/compare.py`.
Raw JSON in `baselines/bluesv_api/data/`, verbose logs (with the DEBUG
`effective bandwidth` lines) in `baselines/bluesv_api/logs/`.

<!-- API_NOTES -->
Reading the table (every ratio below is bluesv ÷ real cuStateVec on the same
config; "k" is the number of targets, and `--ntargets N` always places them on
index bits `0..N-1`, i.e. the *low* bits):

* **`apply_matrix` k = 1..4 is at parity in both precisions** — 0.93–1.03x,
  78–84 % of the A100's 1935 GB/s. That is criterion C4 met at the largest
  qubit count that fits, and it holds across every marshalling variant the
  suite can throw at the shim: host matrix, device matrix, `--layout column
  --adjoint`, `--flush-cache`.
* **Controls are no longer a penalty**: targets 0,1 with one control 1037 vs
  1055 GB/s (0.98x) and with two controls 893 vs 881 (1.01x). Note the suite's
  bandwidth formula already charges only `2^(n − ncontrols)`, so these columns
  are honest about the smaller touched volume; what used to cost us was the
  strided enumeration of it, which the staging kernel now folds into its
  window.
* **k = 5 single precision is ahead of the real library** in both placements —
  795 vs 720 GB/s on bits 0..4 (1.10x) and 991 vs 929 on bits 25..29 (1.07x).
  Both libraries fall off a cliff here (ours 41 %/51 % of peak, NVIDIA's
  37 %/48 %): 2^5 complex amplitudes per thread is where the register file
  runs out.
* **C128 at k = 5 and k = 6 is the one place we are still clearly behind** —
  780 vs 1523 (0.51x) on low targets, 956 vs 1557 (0.61x) on high targets, and
  196 vs 351 (0.56x) at k=6. A C128 group is 32 amplitudes × 16 bytes = 512
  bytes per thread, so the register kernel spills and the staging kernel can
  only field a 32-thread block inside the 40 KiB shared budget. The real
  library evidently has a path we do not; this is the largest single item left
  on the table.
* **`cusv_sampler` went from the worst rows in the sweep to 0.87–0.97x** at
  n=28 and n=30 (1378–1729 GB/s, 71–89 % of peak, i.e. a single streaming pass
  over the state vector). n=24 is still 0.44–0.49x (0.417 ms vs 0.182 in
  single precision), and that is *entirely* fixed cost: timing the two calls
  separately on a uniform state gives preprocess 0.162 ms + sample 0.113
  against the real library's 0.104 + 0.066, i.e. a constant ~0.10 ms of host
  and launch time that a 128 MiB state vector is too small to hide.
* **The generalized-permutation rows are unchanged by M3** and did not need to
  be: the diagonal fast path is flat in k at 1506–1576 GB/s (0.92–0.97x), and
  the *permutation* variants are ahead — 1.03x for perm-only and for `D·P` —
  because we resolve the adjoint host-side and never fall back to a dense
  matrix.
* **`--flush-cache` is a no-op at n=30** for both libraries (8 GiB state vector
  vs 40 MiB of L2): 1616 vs 1621 GB/s for us, 1620 vs 1621 for cuStateVec.
* **`cpu_time` fell from 144–191 µs to 64–92 µs per call**, which is the
  suite's view of the M3 host-path work (the per-call cost inside
  `bluesv.gpu.apply_matrix` itself is ~16 µs; the rest is the benchmark's own
  per-repeat wrapper). At n=30 this is noise, but it is the whole story in
  circuit mode.

---

## C3 — `circuit` mode, all 9 workloads, end to end

### How

The suite has no plugin mechanism, so C3 needs a backend class inside the
package (NOTES §C). Ours is named **`cirq-bluesv`**: `run.py:311-316` hardcodes
that the `cirq` frontend only accepts backends whose name starts with `cirq` or
`qsim` (plus `cutn`), so the name alone satisfies the compatibility rule and
`run.py` needs no patch.

`vendor/` is git-ignored, so the canonical copy of the backend lives in
`bluesv/integration/` and is installed by an idempotent, reversible script that
marks every line it adds:

```bash
python -m bluesv.integration.install            # copy + register + config entry
python -m bluesv.integration.install --check
python -m bluesv.integration.install --uninstall
cuquantum-benchmarks circuit --frontend cirq --backend cirq-bluesv \
    --ngpus 1 --nqubits 20 --benchmark ghz --cachedir .
```

The backend is a thin adapter over `bluesv.cirqsim.CirqRunner`, which lowers each
Cirq operation to a record of `apply_matrix` arguments (controls peeled off
`ControlledOperation`s so they go through our control path, halving the touched
volume) and samples with the bluesv sampler. In the cuStateVec model **fusion is
the caller's job**, so it happens here: `bluesv.fusion` rewrites the lowered list
into dense gates of at most `fusion_max_qubits` qubits before anything is timed —
default 4, `BLUESV_FUSION` on the backend, `0` for one call per Cirq operation
(`docs/decisions/0002-cirq-gate-fusion.md`; the cap sweep and the F-C1…F-C4 verdict are
below).

**Endianness** is the trap here and it is pinned by a test rather than by
benchmark archaeology: `bluesv/tests/test_cirqsim.py` compares full state vectors
against `cirq.Simulator` for QFT, GHZ and a mixed circuit (rx/ry/rz, CNOT, CZ,
SWAP, CZPowGate, a 2-qubit `MatrixGate` and a *controlled* `MatrixGate`) at 5 and
10 qubits, both precisions' worth of tolerance. Cirq qubit `i` maps to
state-vector index bit `i`, but `cirq.unitary(op)` puts `op.qubits[0]` in the
**most** significant matrix index bit while bluesv's `targets[0]` is the **least**
significant one — so `targets` is `op.qubits` reversed. Two further tests pin the
sampler's output bit order to the measurement gate's qubit order.

### Results — all 9 workloads at 20 qubits, single precision, 1024 shots

<!-- CIRCUIT_TABLE -->
| workload | ops | qsim-cusv GPU t (s) | cirq-bluesv GPU t (s) | ratio | post-process |
|---|---|---|---|---|---|
| qft | 55 | 0.009877 (nfused 2) | 0.004388 | 0.44x | n/a (benchmark has no postProcess) |
| iqft | 56 | 0.009984 (nfused 2) | 0.004256 | 0.43x | n/a (benchmark has no postProcess) |
| ghz | 7 | 0.005404 (nfused 4) | 0.002851 | 0.53x | n/a (benchmark has no postProcess) |
| simon | 9 | 0.005577 (nfused 2) | 0.002030 | 0.36x | PASS |
| hidden_shift | 10 | 0.006292 (nfused 4) | 0.002909 | 0.46x | n/a (benchmark has no postProcess) |
| qaoa | 79 | 0.032559 (nfused 2) | 0.004724 | 0.15x | n/a (benchmark has no postProcess) |
| qpe | 56 | 0.028263 (nfused 2) | 0.003666 | 0.13x | n/a (benchmark has no postProcess) |
| quantum_volume | 107 | 0.030722 (nfused 4) | 0.004916 | 0.16x | n/a (benchmark has no postProcess) |
| random | 54 | 0.010375 (nfused 4) | 0.004357 | 0.42x | n/a (benchmark has no postProcess) |

`qsim-cusv` is qsim's cuStateVec integration on the same frontend, same qubit
count, same shot count — the strongest single-GPU baseline the suite offers
here. **Both sides are now fused**, and both columns show it:

* `ops` is no longer the raw Cirq operation count — `compile()` returns the
  *fused* list, so the column reports **fused `apply_matrix` calls** issued per
  repeat (plan §3.7). The raw→fused deltas on these same circuits, at the
  default cap 4 and with F3 commutation on, are qft 220→55 (**4.00x**), iqft
  220→56 (3.93x), ghz 20→7 (2.86x), simon 37→9 (4.11x), hidden_shift 90→10
  (9.00x), qaoa 610→79 (**7.72x**), qpe 238→56 (4.25x), quantum_volume 300→107
  (2.80x), random 264→54 (4.89x) — **1999 raw operations become 433 calls**. The
  raw column is what the pre-fusion edition of this table carried. (`random`'s
  generator is unseeded; the suite's cached pickle is 264 raw ops, where the plan
  §3.4b host-only table generated a fresh 267-op circuit.)
* the **F2→F3 delta** on those same cached circuits, measured by replaying each
  through `fuse` with `commute` off then on — a controlled A/B, one circuit, two
  planners: qft 91→55, iqft 82→56, qpe 79→56, random 55→54, and *no change at
  all* on ghz, simon, hidden_shift, qaoa, quantum_volume. The off column
  reproduces every F2 number in this table's previous edition exactly, which is
  the "`BLUESV_COMMUTE=0` is bit-for-bit the old walk" claim measured rather than
  argued. Nothing regressed — the non-monotonicity risk plan §3.4c flagged (the
  cap-5 qaoa precedent, 170→193) did not materialize.
* the qsim column is **best-of-`--nfused`**, not the suite default. The suite
  hands `qsim-cusv` `--nfused 2` while qsimcirq's own default is 4, so the whole
  grid was re-run at `--nfused 4` as well (`EXTRA="--nfused 4" LOGTAG=_f4`;
  `--nfused` *is* part of the config hash, so both records coexist) and
  `compare_circuit.py` reports the faster one. Giving qsim its own default
  changes no verdict: only ghz, hidden_shift, quantum_volume and random prefer
  nfused 4 at all, and by ≤ 3 %. At 8 MiB a bigger fusion cap mostly costs qsim
  *host* time — iqft is 2.78x slower at nfused 4 (0.027785 s vs 0.009984,
  one run, not repeated), which is why that row is joined at nfused 2.

Reproduce with `bash baselines/run_circuit.sh` (plus the `--nfused 4` variant in
its header) and `python baselines/compare_circuit.py 20`; raw JSON in
`baselines/bluesv_circuit/data/` and `baselines/circuit/data/`. For the F2/F3
A/B, `BLUESV_COMMUTE=0 OURS=/tmp/f2 bash baselines/run_circuit.sh` — like
`BLUESV_FUSION`, it is not part of the suite's config hash, so it needs its own
cachedir or it overwrites the run it is being compared against. (`compare_circuit.py`
picks the *fastest* record per backend and qubit count, which silently mixes
settings — and, since the suite hashes the hostname into the config, also mixes
sessions on a container that was restarted. Prune stale records before reading a
table.)

**These are post-M3, post-fusion numbers.** At 20 qubits a state vector is 8 MiB
and every kernel here is microseconds, so the benchmark measures *per-call
overhead*, not bandwidth — `gpu_time` and `cpu_time` agree to four digits in
every record. M3 was the first half: before it, `apply_matrix` cost ~83 µs of
host time and qft took 21.3 ms (1.96x qsim-cusv, i.e. ~18 ms of the 21 was our
Python). Fusion is the second half, and in this regime it works by removing
*calls*, not passes — it attacks what is left of that same host cost: qft
7.2 → 4.4 ms, qaoa 15.7 → 4.7 ms (3.3x, on 7.7x fewer calls),
quantum_volume 8.8 → 4.9, random
8.4 → 4.4. **cirq-bluesv is faster than qsim-cusv on all nine** — 0.13x–0.53x —
and, unlike the pre-fusion edition of this table, it is now ahead of a qsim that
is allowed its own best fusion cap.

At this size F3's extra fusion buys nothing measurable and was not expected to:
qft's 91→55 records move the run 4.56 → 4.39 ms and qpe's 79→56 move it 4.17 →
3.67 ms, but ghz, simon and qaoa — whose record counts are *identical* under both
planners — spread by 1.6–4.7 % between the two sessions, which is the noise band
at 8 MiB. This table is a correctness-and-no-regression check for F3; the n=30
table below is where it is measured.

The honest caveat is the other side of that coin: this table says little about
kernel quality. At 20 qubits neither backend is bandwidth bound, and the api
sweep at n=30 above is where the kernels are actually measured. It is also not
the regime fusion was built for: at 8 MiB a saved pass is worth microseconds, so
what fusion buys here is saved *launches*, not saved bandwidth. The n=30 table
below is the bandwidth test, and it is a much narrower result.

### Results — four dense workloads at 30 qubits, where bandwidth decides

At n=30 the state vector is 8 GiB and one `apply_matrix` call is one full
streaming pass — ~10.6 ms in single precision, per the api table above — so
passes saved are the only currency and per-call host time is invisible outright.
This is also the regime of the QAOA p=5 comparison below. Same suite, same frontend, same cached circuits
on both backends (the two cachedirs' `circuits/*.pickle` are byte-identical),
`NQ=30 WORKLOADS="qft qaoa quantum_volume random"`:

<!-- CIRCUIT_TABLE_N30 -->
| workload | raw ops | ops (fused) | F-C2 | qsim-cusv GPU t (s) | cirq-bluesv GPU t (s) | ratio |
|---|---|---|---|---|---|---|
| qft | 480 | 120 | 4.00x | 1.940885 (nfused 4) | 1.383588 | **0.71x** |
| qaoa | 1365 | 170 | 8.03x | 1.825078 (nfused 4) | 1.905024 | **1.04x** |
| quantum_volume | 450 | 161 | 2.80x | 1.879497 (nfused 4) | 1.806420 | **0.96x** |
| random | 611 | 110 | 5.55x | 1.329509 (nfused 4) | 1.232441 | **0.93x** |

Raw counts come from replaying the run's own cached gate sequence through
`CirqRunner.compile` with `fusion_max_qubits` 0 vs 4; the fused column
reproduces the benchmark's recorded `nops` on all four. The qaoa row was
re-measured at HEAD `a7a8280` on 2026-10-14: HEAD's fuser emits the same 170 records, and the suite ran on the
same cached circuit. The fusion ratios mirror
n=20 — qaoa 8.03x, random 5.55x, quantum_volume 2.80x, qft 4.00x.

**This is the post-F3 edition of the table, and qft is the whole story.** Before
commutation-aware clustering (plan §3.4c) the same four rows read qft 211 records
/ 2.298842 s / **1.18x**, qaoa 170 / 1.904403 / 1.05x, quantum_volume 161 /
1.809660 / 0.96x, random 110 / 1.233651 / 0.93x. F3 halves qft's record count
(211→120, 2.27x→4.00x) and takes 0.92 s off its wall time — **1.66x faster than
F2 bluesv and 0.71x of qsim-cusv**, a workload we were 1.18x *behind* on. The
other three emit the same *number* of records under both planners (qaoa and
quantum_volume emit the identical partition; random's differs but still lands on
110), and their times move by 0.02–0.26 %, i.e. inside the noise floor measured
below. qft's per-pass cost rises from 10.90 to 11.53 ms as the average
record gets wider — still inside the flat k≤4 band, and 1.77x fewer passes buys
far more than a 6 % wider pass costs.

**Here the qsim baseline choice matters, and using the suite default would have
flattered us.** At n=30, qsim is 2.3–2.6x faster with `--nfused 4` than with the
suite's `--nfused 2` (qft 1.941 vs 4.869 s, qaoa 1.825 vs 4.708, quantum_volume
1.879 vs 4.707, random 1.330 vs 3.050) — the exact opposite of the n=20 regime,
because passes saved now dominate host cost. Every ratio above is against the
stronger nfused-4 record; against the suite default the same four rows would
read 0.38x–0.47x, i.e. a 2.5x-too-weak baseline and not an honest n≥28
comparison.

So: **ahead of qsim-cusv on qft (0.71x), quantum_volume (0.96x) and random
(0.93x), and 1.04x on qaoa** at the default cap — every workload inside F-C3's
≤1.1x, with nothing left open. For scale, an unfused bluesv would issue qaoa's
1365 raw ops as 1365 passes — ~14 s at ~10.6 ms each — against the 1.91 s it now
takes. The QAOA p=5 section below measures the same effect with and without the
fuser.

**qft's 0.92 s is commutation's, and here is the controlled A/B.** Same session,
same cached circuit, same cap 4, only `BLUESV_COMMUTE=0`: **211 records,
2.297987 s** — the F2 planner reproduced to 0.04 % of the 2.298842 s this table
carried before F3 (and our own run-to-run spread is ≤ 0.02 %, qsim's 0.05 %). So
the 1.383588 s is not a session, a container or a driver: flipping one flag on
one code path moves qft 1.66x, and flipping it back lands on the old number.

That also retires the fix F2 recommended. **The adaptive cap is no longer
needed**: cap 5 got qft to 119 records / 1.923251 s / 0.99x of qsim, and F3 gets
essentially the same record count (120) at **cap 4** for 1.383588 s / 0.71x —
i.e. the records cap 5 was buying, without its measured 1.40x per-pass penalty
and without the qaoa regression it brings along. What that leaves unmeasured is
cap 5 *combined with* F3; the sweep below is a pre-F3 measurement throughout, and
nothing here needs it re-run, since cap 4 now wins qft outright.

### The fusion cap: k ≤ 4 is the knee, measured at 8 GiB

`BLUESV_FUSION` ∈ {2,3,4,5}, n=30, cheapest-first, one cachedir per cap (the cap
is not part of the suite's config hash, so a sweep must not share a directory).
**This whole sweep is a pre-F3 measurement** — the F2 order-preserving planner,
i.e. what `BLUESV_COMMUTE=0` now reproduces. It is kept as measured because its
conclusion (per-pass cost is flat through k=4 and jumps 1.40x at k=5) is a
property of the *kernel*, not of the planner, and because it is what makes the
cap-4 default right; only the qft row's cap-5 numbers are superseded, by the
paragraph above:

| cap | qft ops / s | qaoa ops / s | quantum_volume ops / s | random ops / s | ms per fused op |
|---|---|---|---|---|---|
| 2 | 450 / 4.929 | 463 / 5.065 | 435 / 4.767 | 287 / 3.149 | 10.94–10.97 |
| 3 | 239 / 2.603 | 407 / 4.408 | 248 / 2.702 | 161 / 1.777 | 10.83–11.04 |
| **4** | **211 / 2.299** | **170 / 1.904** | **161 / 1.810** | **110 / 1.234** | **10.90–11.24** |
| 5 | 119 / **1.923** | 193 / 3.042 | 127 / 1.995 | 86 / 1.313 | 15.27–16.16 |

The `ms per fused op` column is the per-pass cost, and it is the whole
explanation: **flat at 10.8–11.2 ms through k=4** on all four workloads, then a
uniform **~1.40x penalty at k=5** (15.3–16.2 ms). That is plan §3.2's k≤4 claim —
derived from the api sweep's 1501–1616 GB/s at k≤4 vs 795 at k=5 — confirmed
end to end on real circuits at the largest size that fits. (The api sweep
predicts ~1.9x for a pure k=5 kernel; the end-to-end 1.40x is diluted by the
1q/2q/3q records that remain in the list.) The absolute value is the second
check: 10.9 ms is what that same api row says a single-precision n=30
`apply_matrix` pass costs (0.0106–0.0114 s at k=1..4), so at cap ≤ 4 essentially
every fused record is running at full streaming rate and nothing is being lost
between the fuser and the kernel.

Cap 5 therefore pays only when it removes more than 1.40x of the records, which
is exactly what happens: qft 211→119 = 1.77x → 0.84x wall time, while
quantum_volume (1.27x) and random (1.28x) fall short and get 6–10 % slower, and
**qaoa's greedy clustering actually regresses at cap 5** (170→193 records,
1.60x wall time, 1.05x → 1.67x vs qsim) — the same non-monotonicity the
host-only n=20 sweep flagged at 79→81, larger here. Caps 2 and 3 are never
competitive (2.1–2.7x and 1.13–2.31x of cap 4); at n=30 these circuits are
nearly all 2-qubit ops, so a 2-qubit cap barely fuses qft or quantum_volume at
all (1.07x / 1.03x).

**`fusion_max_qubits=4` stays the default** — best on 3 of 4 workloads and never
bad — and this sweep is single precision only; C128 k=5 is the known 0.51x
library gap, so 4 is right there a fortiori. **Post-F3 it is best on all four**:
the one row cap 5 won was qft, and cap 4 with commutation beats cap 5 without it
by 1.39x (1.384 vs 1.923 s). The knee did not move — commutation changes how many
records a cap produces, not what a k-qubit pass costs.

### Three further F2 checks — two settled, one flagged

**Keep-heuristic: cheapest-first, confirmed on wall time.** Plan §3.4b chose it
on op counts and deferred the decision to F2 wall time; that is now settled.
Against `most_members` at n=30, cap 4, same session and circuits: qaoa
1.904537 → 2.431241 s (**1.277x**, against a 0.02 % noise floor), qft 1.028x,
random 1.016x, and only quantum_volume goes the other way by 0.19 %. `cluster.py`
is unchanged. The n=20 nine-workload version of the same comparison arbitrates
nothing — three workloads with *identical* op counts under both heuristics
spread by 2.6–12.5 %, which is the noise band at 8 MiB. One side-finding worth
keeping: **fewer records is not the same as faster.** `most_members` emits one
*fewer* qft record (210 vs 211) and runs 2.8 % slower — its records are wider on
average, and even in the k ≤ 4 band where the sweep above finds per-pass cost
flat within 4 %, that is enough to flip the ordering. Op count is a proxy; wall
time is the criterion, which is exactly why plan §3.4b deferred this to F2.

**Matrix-cache dilution (plan §6 risk): not visible.** Fused matrices are more
distinct than raw gates, so the M3 ≤64 KiB content cache was expected to hit
less often and re-expose the ~24 µs `_prepare_matrix` upload. In the n=30
records `cpu_time − gpu_time` is **+10 to +21 µs on runs of 1.2–2.3 s** (0.001 %)
and stays inside 10–65 µs at *every* cap, including cap 2 (450 records) and cap 5
(fewer but more distinct matrices). All host work is hidden behind the kernels.
The caveat is what this measurement can see: it rules out a *host-visible* cost,
not a miss that ends up on the GPU critical path — that needs the cache's own
hit counter.

**Fusion's host cost is outside the timed region, and qaoa is now the outlier.**
`transpile` (the suite's `preprocess_circuit` bucket, and exactly the
`lowered N operations in X s` log line) at n=30 is qft 22.7 ms, quantum_volume
13.7, random 27.0 — and **qaoa 220.0 ms**. Per raw op that is 47/30/44 µs
against qaoa's **161 µs**, where n=20 measured 22 µs/raw-op: ~7x worse per op.
qaoa at p=1 is a complete graph, so raw ops grow as O(n²) (610 → 1365) *and* the
clusters merging builds get denser, so the tensordot work per op rises too. It
is 0.22 s against a 1.90 s timed run, it is cap-independent (225–233 ms at every
cap), and it is amortized over the suite's replays — but it is the trigger plan
§6 named for memoizing composition per (member-matrix-ids, positions), and
anyone benchmarking n>30 or p>1 should expect to need it. Not implemented.

**F3 makes that host cost 1.33x, and it is still the right trade.** Timing
`fuse()` alone on the four n=30 circuits, best of 7, `commute` off then on:
qaoa 36.0 → 46.5 ms, qft 13.7 → 22.1, quantum_volume 11.9 → 15.3, random
18.0 → 22.0 — **+26 ms in total**. The two costs are the per-record diagonality
scan (a 4^m mask, m ≤ 4) and the coexistence bookkeeping (`touch` is a dict of
*lists*, and merging now unregisters and re-registers rather than overwriting);
the ratio is unchanged under `python -O`, so the invariant asserts are not the
driver. Note this is charged even where F3 changes nothing — qaoa, quantum_volume
and random emit identical records and still pay 1.22–1.29x. The trade is
nonetheless lopsided: qft pays **+8 ms of host time, once, outside the timed
region**, and gets **−0.92 s of GPU time on every repeat**. Composition, the
dominant term, is untouched (`compose.py` has no F3 changes), so the memoization
lever plan §6 names still applies unchanged.

### Fusion verdict — F-C1 … F-C4 (`docs/decisions/0002-cirq-gate-fusion.md` §2)

| | criterion (shorthand) | verdict |
|---|---|---|
| **F-C1** | correctness with fusion on: state vectors match `cirq.Simulator`, `simon` still passes, full suite green | **met** — `python -m pytest bluesv/ -q`: **2081 passed**, 0 failed, 0 skipped (1884 pre-F3; the new parametrized `diagmix` shape and the F3 tests are the rest). Every `test_cirqsim.py` state-vector comparison runs at fusion 4 *and* 0, both precisions; the Cirq differential oracle now covers a diagonal/dense mix at three caps, i.e. exactly the circuits where F3 reorders; `simon` post-processing PASSes with commutation on and the direct `y · s ≡ 0 (mod 2)` check holds on all 1024 shots |
| **F-C2** | ≥ 2.5x fewer `apply_matrix` calls on qft/iqft, qaoa, quantum_volume, random at n=20 | **met** — qft 4.00x, iqft 3.93x, quantum_volume 2.80x, random 4.89x, qaoa 7.72x, and qft is 4.00x at n=30 too. qft was the one gap (2.42x / 2.27x) and F3's commutation-aware clustering closed it at the default cap, not by weakening the criterion and not by moving to cap 5 |
| **F-C3** | ahead of qsim-cusv on all 9 at n=20, **and** ≤ 1.1x qsim-cusv at n=28–30 on qft/qaoa/quantum_volume/random | **met** — first half clean: 0.13x–0.53x on all nine, against qsim's *best* nfused. Second half now 4 of 4: **qft 0.71x**, qaoa 1.04x, quantum_volume 0.96x, random 0.93x. qft was 1.18x before F3; the controlled A/B (`BLUESV_COMMUTE=0`, same session, same circuit: 2.297987 s vs 1.383588 s) attributes the whole 1.66x to commutation, and the qsim baseline re-measured on this container reproduces to 0.02 % (1.941270 vs 1.940885 s). The adaptive cap F2 recommended is no longer needed |
| **F-C4** | transparent: on by default, `fusion_max_qubits=0` bit-for-bit, reachable from the benchmark backend without editing the suite | **met** — default 4 in `CirqRunner`; `0`/`None` returns the *same record objects* in the same order (identity, pinned by a test), so the escape hatch is bit-for-bit; `BLUESV_FUSION` on the installed `cirq-bluesv` backend selects the cap with zero suite edits, which is how the sweep above was run, and `BLUESV_COMMUTE=0` is the same lever for F3 (it reproduces the F2 planner's record counts exactly on all nine workloads). One cosmetic wart: the suite stamps `nfused: 1` into our JSON regardless of the cap, so **only the log line and the cachedir identify which cap produced a record** — and neither env var is in the suite's config hash, so a sweep needs one cachedir per setting |

**All four criteria are clean.** The single open item after F2 was qft, on both
F-C2 and F-C3, with one cause: the greedy walk preserved order and could not
slide a gate backwards, and qft's CZ ladder — whose gates pairwise share exactly
one qubit — is the worst case for that. qsim won qft because its fuser can. F3
(plan §3.4c) lets clusters coexist on a shared qubit when neither is *dense* on
it, which is exactly the CZ-ladder case, and qft goes 211 → 120 records and
1.18x → 0.71x of qsim. Nothing else regressed: at n=20 five of the nine
workloads (ghz, hidden_shift, qaoa, quantum_volume, simon) produce the
*identical* cluster partition under both planners, and the remaining three —
iqft 82→56, qpe 79→56, random 55→54 — improve.

What is bought with what: **+26 ms of one-time host fusion cost across the four
n=30 workloads**, against −0.92 s of GPU time per repeat on qft. The costs left
on the table are the ones plan §3.4c declined on purpose — per-qubit
block-diagonality (a CNOT is diagonal on its control), diagonal runs through the
generalized-permutation path, and any relation beyond "disjoint, or both
diagonal".

**One known limit, flagged not fixed.** Letting clusters coexist means more of
them stay open, and `cluster.py` caps that at `_MAX_OPEN = 64` (past it, the
least-recently-touched cluster closes — a fusion-quality cost, never a
correctness one). No workload here reaches it, but the headroom is not
comfortable: qft peaks at 22 open clusters at n=20 and **47 at n=30**, and it
grows with the ladder, so a qft much wider than 30 qubits would begin evicting
and would fuse worse than this section predicts. 64 is kept as designed rather
than tuned on the one workload that approaches it.

The "QAOA p=5 at 30 qubits" section below was re-measured at HEAD `a7a8280` on 2026-10-14, with the fuser in
place: bluesv is 1.06x qsim's time end to end, and its kernels are at 1.01x of
NVIDIA's on the identical unfused op list.

### `simon` — the suite's only implicit correctness gate

`Simon.postProcess` (`benchmarks/simon.py:150-165`) walks blocks of `n−1`
measured bit strings through a null-space computation and only returns `True`
once it finds a linearly independent block; wrong bit strings make it loop or
raise. It **passes on bluesv** — visible in the JSON as the `cpu_post_time` key,
which the runner writes only when `postProcess` returned truthy.

Note that `qsim-cusv` never reaches this gate at all: `backend_qsim.py` returns
`post_res = None  # TODO`, and `postProcess(None)` short-circuits to `False`.
**`cirq-bluesv` is the only GPU backend in this 0.3.2 tree that actually clears
Simon's post-processing.**

Stronger than the suite's own check, we verified the algebra directly: for the
benchmark's own secret string `s` (seeded, `1101000111` at 20 qubits), **all 1024
sampled outcomes `y` satisfy `y · s ≡ 0 (mod 2)`** — which is exactly Simon's
promise and is not something a subtly wrong simulator produces.

---

## QAOA p=5 at 30 qubits — one real workload, at the size that fits

Everything above is either synthetic single calls (C2/C4's api sweep) or 20
qubits (C3), where an 8 MiB state vector means the suite measures per-call
overhead rather than kernels. This section is the missing case: **a real
circuit, at the largest qubit count an 80 GB A100 holds**, where the state
vector is 8 GiB and every call is a full streaming pass.

The circuit is the suite's own QAOA generator — MaxCut on a complete graph, per
edge `CNOT · Rz · CNOT`, per layer an `Rx` mixer — at `n=30, p=5`, but with
seeded *random* γ/β instead of the benchmark's degenerate `γ=β=π`, so a wrong
gate cannot hide behind a trivial state. That is **6705 gates** (30 H + 5 × (435
edges × 3 + 30 Rx)), single precision, and no measurement.

Two scripts, in `benchmarks/`, answering two different questions:

```bash
PYTHONPATH=. python benchmarks/qaoa_vs_qsim.py --nqubits 30 --p 5
PYTHONPATH=.:benchmarks python benchmarks/qaoa_vs_custatevec.py --nqubits 30 --p 5
```

### End to end vs qsim's cuStateVec backend

<!-- QAOA30_QSIM_TABLE -->
| simulator | sim time | wall (incl. 8 GiB D2H) | bluesv / it |
|---|---|---|---|
| `bluesv.gpu`, 818 fused calls (cap 4, from 6705 ops) | **9.259 s** | 9.259 s (no host copy) | — |
| `qsim-cusv`, `max_fused_gate_size=4` (default) | **8.769 s** | 10.970 s | **1.06x** |
| `qsim-cusv`, `max_fused_gate_size=1` | **23.188 s** | 25.384 s | **0.40x** |

"sim time" is qsim's own self-reported `simu time`, which excludes both fusion
and the device-to-host copy of the final state; bluesv's number excludes those
by construction, so that is the column to compare. Agreement with qsim over
4096 random amplitudes: **max |Δ| = 8.4e-9** against a max amplitude of 2.07e-4
(relative ~4e-5, i.e. float32 accumulation over 6705 gates). bluesv's
compile and fusion (0.42 s) are outside its timed region, as qsim's fusion is
outside `simu time`. Best of 2 runs, re-measured at HEAD `a7a8280` on 2026-10-14.

**bluesv is 6 % behind qsim here, at 11.32 ms per fused call (1518 GB/s).**

### Same question, fusion removed — identical op list, both libraries

`qsim` folds 1-qubit gates into adjacent 2-qubit gates *regardless* of
`max_fused_gate_size`, so no qsim setting produces an unfused run and none of
the numbers above isolate kernel quality. `benchmarks/qaoa_vs_custatevec.py`
therefore drives **the exact op list `CirqRunner.compile()` produces** — same
6705 calls, same order, device-resident state, host marshalling hoisted out of
the timed region for both — through NVIDIA's cuStateVec and through ours:

<!-- QAOA30_DIRECT_TABLE -->
| library | total | per call | effective GB/s | % of 1935 peak | ratio |
|---|---|---|---|---|---|
| real cuStateVec | 71.759 s | 10.702 ms | 1605 | 83 % | 1.00x |
| `bluesv.gpu` | 72.460 s | 10.807 ms | 1590 | 82 % | **1.01x** |

Agreement on the same 4096 amplitudes: **max |Δ| = 5.8e-10**, mean 5.5e-11 —
two orders tighter than against qsim, as it must be, since the two libraries
here execute identical gate groupings and only the kernels differ. Run-to-run
spread is under 15 ms on 72 s for both. Best of 2 runs, re-measured at HEAD `a7a8280` on 2026-10-14.

So the remaining 6 % is in the fusion plan, not the kernels. Per pass over the
state vector we are at parity with NVIDIA, and at 82 % of theoretical peak there
is no kernel headroom left; what is left is how bluesv's fuser groups this
circuit against how qsim's does. Fusion belongs to the caller in the cuStateVec
model (plan §1.1), so that is caller-side work — no kernel in `bluesv.gpu` has
to change for it.

### Two caveats worth keeping

**Parity is a large-`n` statement.** The same comparison at `n=16, p=2` (768
calls, 1 MiB state) goes the other way: 0.022 ms/call for us vs 0.005 ms for
cuStateVec, **4.4x slower**. That is per-call host overhead — the 16 µs of §6
below, against a kernel that no longer takes long enough to hide it. The 1.01x
holds where the vector is big enough for bandwidth to dominate, which is the
regime C4 is about, and the crossover is visible in the M3 record.

**`np.vdot` cannot check the norm at this size.** On a complex64 array of 2^30
entries it accumulates in float32 and returns **0.9005** for a perfectly normal
state — which reads exactly like a simulator bleeding 10 % of its norm. Both
scripts accumulate `<ψ|ψ>` in float64 over 16 M-element chunks instead; the true
values are **1.000030** (bluesv, fused) and **1.000016** (qsim, fused).

---

## Bugs found in `bluesv.gpu` during integration

1. **`apply_generalized_permutation_matrix` rejected a device-resident
   permutation table.** `api._perm_and_diag` used `np.asarray(permutation)`,
   which raises `TypeError: Implicit conversion to a NumPy array is not allowed`
   on a CuPy array — so `--has-perm --location-perm device` died. `diagonals`
   already went through `host_matrix()`, which handles host pointer / NumPy /
   CuPy uniformly; `permutation` now does too. Fixed in `bluesv/gpu/api.py`.

That is the only correctness bug integration turned up. Everything else — the
14-function api surface, both precisions, controls, adjoint, column layout,
device matrices, both sampler blueprints, and 1719 gate applications per
circuit-mode repeat across 9 workloads — worked against the M1+M2 library
unchanged.

---

## M3 (performance) — what each optimization bought

<!-- M3_NOTES -->
Every number in this section is measured on the A100 above. Sweep rows are the
`n=30` api-mode configs in the table (bluesv GB/s, pre-M3 → post-M3);
`perf_smoke` rows are `python -m bluesv.tools.perf_smoke` at n=28 / C64, which
sweeps both target placements and is what the kernel work was iterated
against. The perf_smoke arrows are **step-by-step snapshots**, taken as each
optimization landed; the final table after all six is in `README.md`
("Performance smoke test").

### 1. `cfma` — the complex MAC as four FMAs

`acc = cadd(acc, cmul(m, v))` compiles to **mul + fma + add per component**:
the compiler contracts `a*b+c` but will not *reassociate* `acc + (a·b − c·d)`,
so a complex multiply-accumulate cost 6 instructions where 4 suffice. Every
`apply_matrix` kernel is FMA-issue bound from k=4 up (2^k complex FMAs per
amplitude is already ~80 % of the A100's fp32 FMA rate at k=4), which makes
this the single highest-leverage change of the milestone. `cfma()` now emits
four explicit `__fmaf_rn` / `__fma_rn`.

perf_smoke, high targets, k=1..6: `1612 1599 1528 1257 708 271` →
`1610 1565 1588 1562 984 328`.

### 2. `apply_matrix_stage` — the low-target-bit kernel

If every target sits in the low K+C index bits, a block's 2^C consecutive
groups form exactly one **contiguous 2^(K+C)-amplitude run**, so the block
streams it in and out with linear coalesced accesses and does the group/lane
transpose in padded shared memory (`amps[2^K][NB+1]`) instead of each thread
issuing 2^K requests strided by 2^target. A `CONTIG` template specialization
handles `targets == [0..K-1]` (the benchmark's own layout) with a 2-instruction
index split. `apply_matrix_small` additionally buffers its results in registers
before storing at K ≤ 2, so ptxas merges the stores into one vector
transaction — without it the `cfma` change *regressed* k=2 low from 1517 to 996.

perf_smoke, low targets, k=1..6: `1620 1517 948 576 508 232` →
`1620 1557 1581 1527 793 262`.
Sweep, single: k=3 **945 → 1580**, k=4 **574 → 1501**; double: k=3
**1077 → 1613**, k=4 **913 → 1515**.

### 3. Control bits inside the staging window

The staging kernel originally required every control *above* its window. It may
now contain controls: a zero bit is inserted at each in-window control position
(the required value is already in the block's base index), so the block reads
runs of 2^p contiguous amplitudes, p = the lowest control position — a whole
32-byte sector per run as soon as p ≥ 2. A `HASCTRL` template parameter keeps
the uncontrolled path byte-identical.

Sweep, single, targets 0,1: 1 control **840 → 1037** (0.80x → 0.98x),
2 controls **596 → 893** (0.68x → 1.01x).

### 4. The staging dispatch needs a wide enough block

`apply_matrix_stage` shares its block between the 2^K staged substates and the
2^lognb groups it transposes, so the 40 KiB shared budget caps the block at 64
threads (C64) / 32 threads (C128) once K=5 — and there the one-thread-per-group
register kernel wins. The change in §3 let the dispatch take the staging path
in exactly that regime, which *regressed* k=5-with-controls. The dispatch now requires 64 threads to stage at
all and 128 when the window has to carry control bits.

perf_smoke, low targets k=5: 1 control **505 → 571**, 2 controls
**481 → 565**; C128 k=5 uncontrolled **607 → 848** (a case that had never been
right). Uncontrolled C64 k=5 keeps staging, 806 vs 508 for registers.

### 5. Sampler: one streaming pass, one warp per shot

`sampler_preprocess` built its per-1024-amplitude block sums through the
*general* `abs2sum_bins` kernel — an (n−10)-step `expand_index` per amplitude,
a block reduction per 1024 amplitudes, a `2^(n−10) × n_chunks` partial buffer
and a CuPy `.sum(axis=1)`. `sampler_block_sums<T>` replaces all of it with one
warp per block: 32 coalesced loads per lane, a shuffle reduction, one fp64 out.
`sample_block` walked its block one amplitude at a time per shot (pure load
latency at 1024 shots) and is now **one warp per shot** — 32 amplitudes per
pass, warp inclusive scan, `__ballot_sync` for the first crossing lane. Both
stay deterministic (fixed lane/tree order, no fp atomics), and preprocess is
now a single 1578–1713 GB/s pass, i.e. bandwidth bound.

Sweep (preprocess+sample, the suite sums them into `gpu_time`), single:
n=24 **0.984 → 0.417 ms**, n=28 **7.454 → 1.558**, n=30 **29.155 → 5.307**;
double: n=28 **7.408 → 2.709**, n=30 **28.956 → 9.936**. Against the real
library that is 0.18x → **0.87x** at n=28 and 0.17x → **0.96x** at n=30.

### 6. Per-call host time: 83 µs → 16 µs

Profiled with `cProfile` plus section timers on a loop of `apply_matrix` calls
at n=20 (86.3 µs/call). Four items, largest first:

* **launch, 25.6 µs.** CuPy accepts only a *size-one* NumPy array as a by-value
  kernel parameter and marshals it through `__array_interface__`, which for a
  **structured** dtype detours into the pure-Python
  `numpy.core._internal._array_descr` — ~2.5 µs per argument per launch. The
  `Masks`/`Offs`/`Ints` buffers are now opaque `np.void` dtypes of the same
  size (the driver copies `sizeof(struct)` bytes and never looks at the NumPy
  description). Nop-kernel launch with two struct args: 8.4 → 5.9 µs.
* **`_prepare_matrix`, 24.0 µs**, mostly the synchronous `cudaMemcpy` behind
  `ndarray.set`. Gate matrices ≤ 64 KiB are now cached on the handle **by
  content**, in buffers that survive the bump allocator's per-call reset, so a
  circuit replaying a handful of distinct gates uploads nothing after the first
  pass; a device-resident matrix that is already row-major in the SV precision
  (`--location device`) is used in place, with no host round trip at all.
* **index planning, 21.5 µs** (`plan_groups` + `target_offsets` + the struct
  builds + `_stage_plan`). All of it depends only on the call's *geometry*, so
  it is memoized as a ready-to-launch object (grid, block, shared memory,
  kernel, whole by-value argument tail). Validation lives inside the memoized
  function and its outcome is a pure function of the cache key, so a hit is
  exactly as safe as a miss.
* **`device_sv`, 7.9 µs** — the `UnownedMemory`/`MemoryPointer`/`ndarray` chain
  is memoized per (pointer, size, dtype).

Result: **86.3 → 15.7 µs**, flat in n (measured at n=12/16/20, i.e. pure host
cost). In the sweep this shows up as `cpu_time` 144–191 µs → 64–92 µs, and in
circuit mode it is the whole ballgame — see the C3 table above.

### Tried and rejected — do not repeat

* **Register blocking in the staging kernel** (one thread owning G groups so
  each shared read of a matrix element feeds G FMAs): worse at every K. k=4 low
  targets, G=1 **1173**, G=2 980, G=3 546, G=4 731 GB/s. Occupancy and spills
  cost more than the saved LDS issue.
* **Tuning `_STAGE_ELEMS`** (512 / 1024 / 2048 / 4096 staged amplitudes per
  block): flat within noise at k=2,3 and clearly worse at k=4 with 4096 (884 vs
  1173). Left at 2048, overridable with `BLUESV_STAGE_ELEMS`.
* The *opposite* of a rejection: buffering the stores in `apply_matrix_small`
  is load-bearing at K ≤ 2 (1517 vs 996 without it).

### What is left

In priority order — all of it is recorded as `TODO(M3)` comments at the
relevant kernels, and none of it blocks C1–C4:

1. **C128 at k=5 / k=6** (0.51–0.61x, the largest remaining gap). 32 complex128
   amplitudes is 512 bytes per thread, so the register kernel spills and the
   staging kernel gets a 32-thread block.
2. **k=6 in general** — genuinely compute-bound at ~48 flop/byte; both
   libraries sit at 13–15 % of peak and NVIDIA switches to a 32 MiB-workspace
   path.
3. **A low *control* bit at k=1** — 782 GB/s (1 control) / 487 (2 controls) in
   perf_smoke. This is a sector limit, not a defect: only half (a quarter) of
   every 32-byte sector is ever useful.
4. **Sampler fixed cost at n=24** — ~110 µs of host+launch time per
   preprocess+sample pair against the real library's ~70 µs.
5. `apply_genperm` / `expect_dense` still put the lane on `threadIdx.x`.
   **Measured as not worth changing:** the permutation rows are already 1.03x
   of the real library, and the 0.92–0.97x diagonal rows go through a
   different, already-coalesced kernel.
6. The reduction finalizers are one extra CuPy launch each;
   `apply_matrix_generic` (k ≥ 7) is deliberately naive.
