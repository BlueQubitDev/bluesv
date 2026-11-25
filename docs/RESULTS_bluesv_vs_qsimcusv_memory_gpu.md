# bluesv vs qsim-cuStateVec — peak GPU memory on random circuits

> **Status: RUN COMPLETE (2026-08-18).** All 84 runnable points ran with zero
> errors; the GPU fidelity check passed for both bluesv dtypes (fidelity
> 1.000000000000 vs qsim-cusv). Verdicts, from the n ≥ 22 fit
> `peak = a·2**n·amp_bytes + c` (all three with R² = 1.000000):
>
> * **bluesv/complex64 is a single state vector**: a = 1.00000, c = +22.0 MiB.
> * **bluesv/complex128 is a single state vector**: a = 1.00000, c = +22.0 MiB.
> * **qsim-cusv/complex64 is a single state vector**: a = 1.00000, c = +38.0 MiB.
> * **qsim-cusv/complex128 cannot run** — qsimcirq 0.15.0 is hard-coded single
>   precision; all 28 points recorded as `skipped`.
>
> Full tables are in [Results](#results). The MIG blocker described further down
> was resolved host-side before this run.
>
> **Figures:** [`docs/REPORT_RANDCIRC_MEMORY_GPU.md`](REPORT_RANDCIRC_MEMORY_GPU.md)
> walks through the four plots and adds one thing these tables do not show — a
> fixed-cost/per-depth split of the wall clock, in which qsim's per-run setup
> cost turns out to scale with the state vector (~2 GB/s of it, 4.0 s at n=30)
> while its per-depth-unit cost is 22% *below* bluesv's at n=30.

```bash
# ~15 min of GPU time, 84 points, one fresh process each
PYTHONPATH=. python benchmarks/randcirc_mem_bluesv_vs_qsim.py \
    --out benchmarks/data/randcirc_mem.json | tee benchmarks/data/randcirc_mem.log
python benchmarks/summarize_randcirc_mem.py benchmarks/data/randcirc_mem.json \
    >> docs/RESULTS_bluesv_vs_qsimcusv_memory_gpu.md
```

The script refuses to start with a one-line diagnosis if the device is still
missing, rather than producing 84 identical failures.

---

## The question

Peak device memory, as a function of `n`, for one state vector's worth of work.
The floor is `2**n * 8` bytes in complex64 and `2**n * 16` in complex128. A
simulator that ping-pongs between two device buffers, or keeps the result
resident while building the next one, sits at **2x** that floor and loses one
qubit of headroom — at n=30 complex128 that is the difference between 16 GiB and
32 GiB on an 80 GiB card. This is the metric; wall clock is the footnote.

## Method

**Circuits.** `depth` repetitions of (a U3 with three uniform random angles on
every qubit) + (a brickwork CZ layer, offset alternating 0/1). One depth unit =
two moments. Seed 1234, fixed. Because the RNG is consumed layer by layer, the
depth-10 circuit is bit-for-bit the first 20 moments of the depth-100 one, so
the sweep builds the deepest circuit per `n` once and slices it — every backend
and dtype sees exactly the same gate list. U3 goes in as `cirq.MatrixGate` (the
exact QASM `u3` matrix, global phase included), which both backends consume
without decomposition: bluesv via `cirq.unitary`, qsim via its `kMatrixGate`
translation.

**Grid.** n ∈ {10, 14, 18, 22, 26, 28, 30} × depth ∈ {10, 30, 50, 100} ×
{bluesv, qsim-cusv} × {complex64, complex128} = 112 points, 84 of which can run
(see [What runs](#what-runs-and-what-cannot)). Endpoints n=30 and depth=100 are
both in the grid.

**Memory measurement.** Peak is `total - free` from `cudaMemGetInfo`, sampled by
a thread every millisecond for the whole run, minus a baseline taken immediately
after CUDA context creation. Device-wide on purpose: it is the only ruler that
sees both allocators, since bluesv allocates through CuPy's pool while qsim's
cuStateVec backend calls `cudaMalloc` from C++ where no CuPy statistic can reach
it. CuPy's own pool peak is recorded alongside for bluesv as a cross-check. Note
that the reported overhead therefore *includes* loaded kernel modules and
library workspaces (bluesv's handle carries an 18 MiB workspace by construction,
`bluesv/gpu/handle.py:39`) — which is the point: the fit separates that constant
from the slope.

**Isolation.** Each (backend, dtype, n, depth) point runs in its own process.
The children are `fork()`ed from a parent that has imported cirq but has
deliberately never touched CUDA, so each child creates the CUDA context from
scratch and its baseline is meaningful, while the ~185 s `import cirq` (sympy
and scipy off this filesystem) is paid once instead of 84 times. The circuit
object is inherited copy-on-write.

**Fusion.** Both simulators run at their own default cap of 4 — bluesv's
`CirqRunner` default, qsim's `max_fused_gate_size`. This is the end-to-end
comparison, same framing as `benchmarks/qaoa_vs_qsim.py`; it is not a kernel
comparison.

## What runs, and what cannot

| backend | complex64 | complex128 |
|---|---|---|
| bluesv | runs (`CirqRunner(precision="single")`) | runs (`CirqRunner(precision="double")`, `bluesv/cirqsim.py:DTYPES`) |
| qsim-cusv | runs (`QSimOptions(disable_gpu=False, gpu_mode=1)`) | **impossible — recorded as `skipped`** |

qsimcirq 0.15.0 in this image is single-precision only, and not by
configuration: `qsimcirq/qsim_simulator.py` hardcodes `np.complex64` for every
`initial_state` and asserts `qsim_state.dtype == np.float32` on the way out
(lines 564, 594, 746, 877), and the `qsim_gpu` / `qsim_custatevec` extension
modules are built for `float`. There is no double-precision knob to set. The 28
qsim×complex128 points are written into the JSON with `status="skipped"` and
that reason rather than being dropped, so the summary table states it explicitly.

## Correctness — run on CPU, conventions confirmed

The GPU fidelity check (n=10, depth=10, bluesv vs qsim-cusv, both dtypes) is
built into the sweep and runs first. In the meantime the same comparison was run
with the CPU stand-ins for both backends — `bluesv.ref` (the NumPy reference
model, driven through exactly `CirqRunner.compile`'s lowering) against qsim's
CPU backend — at n=8, depth=4:

| comparison | result |
|---|---|
| `bluesv.ref` (complex128) vs `cirq.Simulator` (complex128) | fidelity **1.000000000000000** |
| `bluesv.ref` (complex128) vs qsim CPU (complex64) | fidelity **0.999999999999942**, max abs delta **6.90e-08** |
| global phase between them | identical (`max abs delta` is unchanged by phase alignment) |
| norms | bluesv 1.000000000000, qsim 1.000000140434 |

6.9e-08 on amplitudes of order 2^-4 is float32 rounding, and it is the whole
discrepancy. This settles the two conventions that are invisible until a
comparison silently fails: the little-endian/big-endian qubit map
(`state_vector_to_cirq`) and the reversed matrix-index order in
`CirqRunner.compile`. Apples to apples is established; the GPU check re-confirms
it at n=10 against the real backends.

## Harness validation

Also exercised without a GPU: circuit construction (moment count, op count),
the depth-slicing prefix property (`slice_depth(deep, 4) == build(depth=4)` →
`True`), and the fork harness — success with a 200 KB payload (larger than the
64 KiB pipe buffer, so the parent's read loop is exercised), an exception in the
child surfacing as `status="error"` with a traceback, and a hung child being
killed at the deadline as `status="timeout"`. Building the largest circuit
(n=30, depth=100, 4450 ops, 200 moments) takes 0.1 s.

## Results

The output of `summarize_randcirc_mem.py` is appended at the bottom of this
file, in this order: the correctness table, peak memory vs the `2**n *
amp_bytes` floor per (backend, dtype, n) with the spread across depths, the
least-squares fit `peak = a * 2**n * amp_bytes + c` over n ≥ 22 (a ≈ 1 means
one state vector, a ≈ 2 means double-buffered) with the constant `c`, the
wall-clock table with the bluesv/qsim ratio, and the list of points that did
not run with reasons.

The fit is restricted to n ≥ 22 because below that the fixed cost exceeds the
state vector and the slope is unidentifiable — at n=10 the vector is 8 KiB
against tens of MiB of library constant, so the `ratio` column there is a
number about the library, not about the state vector.

## Environment blocker (resolved 2026-08-18; kept for the record)

```
$ nvidia-smi --query-gpu=mig.mode.current,mig.mode.pending,memory.total --format=csv
mig.mode.current, mig.mode.pending, memory.total [MiB]
Enabled, Enabled, 81920 MiB

$ nvidia-smi mig -lgi
No GPU instances found: Not Found

$ python -c "from ctypes import CDLL; print(CDLL('libcuda.so.1').cuInit(0))"
100                       # CUDA_ERROR_NO_DEVICE

$ ls /dev/nvidia*
/dev/nvidia0  /dev/nvidiactl  /dev/nvidia-uvm  /dev/nvidia-uvm-tools
                          # no /dev/nvidia-caps, which MIG devices require
```

MIG mode is on with no GPU instances, so the driver exposes no CUDA device at
all; and even if instances existed, this container lacks `/dev/nvidia-caps` and
could not open them. Both are host-side facts. The fix is one root command on
the host, after which the card looks like the plain 80 GB A100 that
`docs/RESULTS_benchmarks_gpu.md` was measured on:

```bash
sudo nvidia-smi -i 0 -mig 0     # then restart the container
```

Attempting it from here is blocked (unprivileged user, and the command is
outside this session's permissions), which is why this is a request rather than
a fix. Alternatively, creating a `7g.80gb` instance would work for complex64 at
n=30 (8 GiB) and complex128 at n=30 (16 GiB); a `1g.10gb` instance would not —
its 9.5 GiB cannot hold the 16 GiB complex128 vector, and the sweep would record
those points as allocation failures.
# bluesv vs qsim-cuStateVec: peak GPU memory on random circuits

Source: `benchmarks/data/randcirc_mem.json` (112 points, 84 ran).  Machine: NVIDIA A100 80GB PCIe, 108 SMs, 79.1 GiB; an empty CUDA context costs 426 MiB, which is subtracted from every peak below.

Circuits: [10, 30, 50, 100] depth units of (U3 on every qubit + brickwork CZ), seed 1234, n = [10, 14, 18, 22, 26, 28, 30], best of 2.

## Correctness

| bluesv dtype | vs | n | depth | fidelity | max abs delta | bluesv norm | qsim norm |
|---|---|---|---|---|---|---|---|
| complex64 | qsim-cusv/complex64 | 10 | 10 | 1.000000000000 | 7.92e-08 | 1.000000062 | 1.000000287 |
| complex128 | qsim-cusv/complex64 | 10 | 10 | 1.000000000000 | 5.62e-08 | 1.000000000 | 1.000000287 |

## Peak GPU memory vs the single-state-vector floor

`peak` is device-wide `total - free` at its maximum during the run, minus the idle-context baseline; `theory` is `2**n * amp_bytes`.

| backend | dtype | n | theory | peak (median over depths) | spread over depths | overhead | ratio |
|---|---|---|---|---|---|---|---|
| bluesv | complex128 | 10 | 0.0000 GiB | 0.0215 GiB | 0.0 MiB | +22.0 MiB | 1408.0000 |
| bluesv | complex128 | 14 | 0.0002 GiB | 0.0215 GiB | 0.0 MiB | +21.8 MiB | 88.0000 |
| bluesv | complex128 | 18 | 0.0039 GiB | 0.0254 GiB | 0.0 MiB | +22.0 MiB | 6.5000 |
| bluesv | complex128 | 22 | 0.0625 GiB | 0.0840 GiB | 0.0 MiB | +22.0 MiB | 1.3438 |
| bluesv | complex128 | 26 | 1.0000 GiB | 1.0215 GiB | 0.0 MiB | +22.0 MiB | 1.0215 |
| bluesv | complex128 | 28 | 4.0000 GiB | 4.0215 GiB | 0.0 MiB | +22.0 MiB | 1.0054 |
| bluesv | complex128 | 30 | 16.0000 GiB | 16.0215 GiB | 0.0 MiB | +22.0 MiB | 1.0013 |
| bluesv | complex64 | 10 | 0.0000 GiB | 0.0215 GiB | 0.0 MiB | +22.0 MiB | 2816.0000 |
| bluesv | complex64 | 14 | 0.0001 GiB | 0.0215 GiB | 0.0 MiB | +21.9 MiB | 176.0000 |
| bluesv | complex64 | 18 | 0.0020 GiB | 0.0234 GiB | 0.0 MiB | +22.0 MiB | 12.0000 |
| bluesv | complex64 | 22 | 0.0312 GiB | 0.0527 GiB | 0.0 MiB | +22.0 MiB | 1.6875 |
| bluesv | complex64 | 26 | 0.5000 GiB | 0.5215 GiB | 0.0 MiB | +22.0 MiB | 1.0430 |
| bluesv | complex64 | 28 | 2.0000 GiB | 2.0215 GiB | 0.0 MiB | +22.0 MiB | 1.0107 |
| bluesv | complex64 | 30 | 8.0000 GiB | 8.0215 GiB | 0.0 MiB | +22.0 MiB | 1.0027 |
| qsim-cusv | complex64 | 10 | 0.0000 GiB | 0.0371 GiB | 0.0 MiB | +38.0 MiB | 4864.0000 |
| qsim-cusv | complex64 | 14 | 0.0001 GiB | 0.0371 GiB | 0.0 MiB | +37.9 MiB | 304.0000 |
| qsim-cusv | complex64 | 18 | 0.0020 GiB | 0.0391 GiB | 0.0 MiB | +38.0 MiB | 20.0000 |
| qsim-cusv | complex64 | 22 | 0.0312 GiB | 0.0684 GiB | 0.0 MiB | +38.0 MiB | 2.1875 |
| qsim-cusv | complex64 | 26 | 0.5000 GiB | 0.5371 GiB | 0.0 MiB | +38.0 MiB | 1.0742 |
| qsim-cusv | complex64 | 28 | 2.0000 GiB | 2.0371 GiB | 0.0 MiB | +38.0 MiB | 1.0186 |
| qsim-cusv | complex64 | 30 | 8.0000 GiB | 8.0371 GiB | 0.0 MiB | +38.0 MiB | 1.0046 |

### Fit `peak = a * 2**n * amp_bytes + c`, n >= 22

| backend | dtype | slope a | intercept c | R^2 | verdict |
|---|---|---|---|---|---|
| bluesv | complex128 | 1.00000 | +22.0 MiB | 1.000000 | **exactly one state vector** |
| bluesv | complex64 | 1.00000 | +22.0 MiB | 1.000000 | **exactly one state vector** |
| qsim-cusv | complex64 | 1.00000 | +38.0 MiB | 1.000000 | **exactly one state vector** |

## Wall clock (best of repeats, seconds)

| n | depth | bluesv/complex128 | bluesv/complex64 | qsim-cusv/complex64 | bluesv c64 / qsim |
|---|---|---|---|---|---|
| 10 | 10 | 0.0006 | 0.0007 | 0.0054 | 0.14x |
| 10 | 30 | 0.0015 | 0.0013 | 0.0112 | 0.12x |
| 10 | 50 | 0.0022 | 0.0025 | 0.0187 | 0.14x |
| 10 | 100 | 0.0041 | 0.0046 | 0.0318 | 0.14x |
| 14 | 10 | 0.0008 | 0.0008 | 0.0069 | 0.11x |
| 14 | 30 | 0.0024 | 0.0020 | 0.0145 | 0.14x |
| 14 | 50 | 0.0037 | 0.0043 | 0.0230 | 0.19x |
| 14 | 100 | 0.0080 | 0.0071 | 0.0459 | 0.15x |
| 18 | 10 | 0.0012 | 0.0012 | 0.0081 | 0.15x |
| 18 | 30 | 0.0032 | 0.0033 | 0.0202 | 0.16x |
| 18 | 50 | 0.0052 | 0.0045 | 0.0299 | 0.15x |
| 18 | 100 | 0.0098 | 0.0098 | 0.0557 | 0.18x |
| 22 | 10 | 0.0044 | 0.0022 | 0.0262 | 0.08x |
| 22 | 30 | 0.0130 | 0.0063 | 0.0440 | 0.14x |
| 22 | 50 | 0.0214 | 0.0105 | 0.0576 | 0.18x |
| 22 | 100 | 0.0428 | 0.0208 | 0.1045 | 0.20x |
| 26 | 10 | 0.0768 | 0.0385 | 0.3187 | 0.12x |
| 26 | 30 | 0.2274 | 0.1139 | 0.3781 | 0.30x |
| 26 | 50 | 0.3777 | 0.1892 | 0.4603 | 0.41x |
| 26 | 100 | 0.7556 | 0.3779 | 0.6429 | 0.59x |
| 28 | 10 | 0.3326 | 0.1664 | 1.1885 | 0.14x |
| 28 | 30 | 0.9850 | 0.4917 | 1.4003 | 0.35x |
| 28 | 50 | 1.6386 | 0.8171 | 1.7028 | 0.48x |
| 28 | 100 | 3.2730 | 1.6317 | 2.4102 | 0.68x |
| 30 | 10 | 1.4421 | 0.7184 | 4.5529 | 0.16x |
| 30 | 30 | 4.2758 | 2.1246 | 5.7886 | 0.37x |
| 30 | 50 | 7.1143 | 3.5313 | 6.8575 | 0.51x |
| 30 | 100 | 14.2305 | 7.0528 | 9.7907 | 0.72x |

## Points that did not run

| backend | dtype | points | status | reason |
|---|---|---|---|---|
| qsim-cusv | complex128 | 28 (n=[10, 14, 18, 22, 26, 28, 30], depth=[10, 30, 50, 100]) | skipped | qsimcirq is single-precision only (np.complex64 hardcoded in qsim_simulator.py; the qsim and cuStateVec C++ backends are built for float) |

