# Random-circuit peak-RAM benchmark on CPU: bluesv.ref, bluesv.cpu vs qsim

**Date:** 2026-09-01 · **Machine:** Intel VM (20 CPUs = 10 Ice Lake cores x
SMT2, 157 GiB RAM) ·
**Runs:** `20260901-212029-e6c564` (~54 min, all three backends) and
`20260901-223140-4d52da` (~9 min, bluesv-cpu + qsim-cpu after the CPU4
kernel tuning; the ref numbers below are from the first run — ref was not
touched by the tuning) ·
**Script:** `benchmarks/randcirc_mem_cpu.py` ·
**Data:** `benchmarks/data/randcirc_mem_cpu.json` (run 1),
`benchmarks/data/randcirc_mem_cpu_v2.json` (run 2)

This is the CPU analog of `benchmarks/randcirc_mem_bluesv_vs_qsim.py`
(the 2-GPU peak-device-memory sweep): the same random U3 + brickwork-CZ
circuits, the same headline question — does the simulator hold exactly
**one** state vector, i.e. is `peak_alloc / (2**n * 8)` ~1 or ~2+ — but
measured as peak **host RSS** instead of `cudaMemGetInfo`.

The first edition of this sweep (run `20260901-185925-9ed286`) had only
two backends and one caveat framing everything: bluesv had no production
CPU engine, so its side was the NumPy reference model `bluesv.ref`, which
converged to ~7 state vectors and ~100x qsim's wall clock. Those numbers
motivated `docs/decisions/0003-cpu-numba-avx.md`; this edition adds the engine that plan
produced, **`bluesv-cpu`** (`bluesv.cpu.CpuStateVec`, in-place Numba JIT
kernels, after the plan's CPU4 tuning pass: planar re/im arithmetic plus
k=1..4-specialized kernels), as a third backend. All three run the
identical circuits;
the two bluesv backends additionally share the identical lowering and
fusion records (`CirqRunner.compile` conventions, `bluesv.fusion` at
cap 4), so the comparison isolates the engine.

## Method

- Every (backend, n, depth) point runs in its own forked child
  (`fork_run`, reused from the GPU script), so allocators never mix.
- Peak RSS is polled by a thread every ~1 ms
  (`psutil.Process().memory_info().rss`); a baseline taken right before
  simulator setup is subtracted. `getrusage` `ru_maxrss` is recorded as
  a cross-check.
- All backends run **complex64** with fusion cap 4. qsim-cpu is
  `qsimcirq.QSimSimulator` with `cpu_threads=20` (all cores),
  `simulate_into_1d_array`. bluesv-ref applies each fused record with
  `bluesv.ref.apply_matrix`; bluesv-cpu applies the same records with
  `CpuStateVec.apply_matrix`. For bluesv-cpu the child loads the numba
  kernels (cached-JIT) *before* the RSS baseline, mirroring how qsim's
  AOT-compiled import also precedes the baseline — the ruler measures
  the simulation, not LLVM.
- Sweep: `--nqubits 10 14 18 22 26 28 30 --depths 10 30 --repeats 2
  --ref-max-nqubits 28`. Versions: numpy 1.26.4, numba 0.61.2,
  cirq 1.4.1, qsimcirq 0.17.0, psutil 7.0.0.

## Correctness

Both bluesv backends vs qsim-cpu at n=10, d=10 (all complex64):

- bluesv-ref: fidelity = 0.9999999999997735, max|Δ| = 6.22e-08
- bluesv-cpu: fidelity = 0.9999999999997053, max|Δ| = 7.53e-08
  (run 2, with the tuned kernels, reproduces max|Δ| = 7.53e-08 exactly)

Pure float32 rounding in both cases (the historical CPU check in
`docs/RESULTS_bluesv_vs_qsimcusv_memory_gpu.md` saw 6.90e-08). bluesv-cpu's
engine-level proof is the differential test suite, which runs the full
backend-parametrized suite against `bluesv.ref` (see
`bluesv/tests/conftest.py: BACKENDS`).

## Peak memory (the headline)

`peak_alloc` = polled peak RSS minus pre-setup baseline; `theory` =
`2**n * 8` bytes (one complex64 state vector); `ratio` = peak/theory.
Depth has no effect on peak (d=30 agrees except two qsim d=30 points per
run whose baseline subtraction glitched — high in run 1, near zero in
run 2; their `ru_maxrss` confirms ~1 sv), so the table shows d=10.
qsim/bluesv-cpu cells are run 2; bluesv-ref is run 1.

| n  | theory GiB | qsim-cpu GiB (ratio) | bluesv-cpu GiB (ratio) | bluesv-ref GiB (ratio) |
|----|-----------:|---------------------:|-----------------------:|-----------------------:|
| 10 | 7.6e-06    | 0.0023 (304)         | 0.0031 (409)           | 0.0044 (580)           |
| 14 | 1.2e-04    | 0.0026 (21.4)        | 0.0033 (27.0)          | 0.0427 (350)           |
| 18 | 0.0020     | 0.0044 (2.27)        | 0.0052 (2.64)          | 0.0959 (49.1)          |
| 22 | 0.0313     | 0.0338 (1.082)       | 0.0345 (1.104)         | 0.508 (16.2)           |
| 26 | 0.5        | 0.5024 (1.0049)      | 0.5033 (1.0065)        | 3.660 (7.32)           |
| 28 | 2.0        | 2.0024 (1.0012)      | 2.0034 (1.0017)        | 14.200 (7.10)          |
| 30 | 8.0        | 8.0024 (1.0003)      | 8.0032 (1.0004)        | skipped (see below)    |

Small-n ratios are inflated for all backends only because fixed setup
overhead dwarfs a KiB-scale state; the asymptote is what matters.
Linear fits over n≥22, d=10 (run 2):

- **qsim-cpu:** slope 0.99998, intercept +2.6 MiB, R² = 1.000000.
- **bluesv-cpu: slope 1.00001, intercept +3.3 MiB, R² = 1.000000** —
  exactly one state vector, the same clean story as qsim-cpu and as
  bluesv's own GPU engine. The kernels are strictly in place (per-thread
  2^k scratch, zero-bit-insertion index walk, no index arrays), so this
  is structural — and it survived the CPU4 kernel tuning unchanged.
- **bluesv-ref: slope 6.97, intercept +245 MiB** (R² = 0.99993) — the
  known, deliberate auditability trade (complex128 accumulation, int64
  fancy-index arrays per fused gate).

## Wall clock

`best_s` = fastest of 2 repeats, simulation only. qsim/cpu columns are
run 2 (post-CPU4-tuning kernels); ref is run 1:

| n  | qsim d=10 | qsim d=30 | cpu d=10 | cpu d=30 | ref d=10 | ref d=30 | cpu/qsim | ref/cpu |
|----|----------:|----------:|---------:|---------:|---------:|---------:|---------:|--------:|
| 10 | 0.004 s   | 0.010 s   | 0.001 s  | 0.002 s  | 0.001 s  | 0.004 s  | 0.3x     | ~1x     |
| 14 | 0.008 s   | 0.017 s   | 0.004 s  | 0.010 s  | 0.010 s  | 0.031 s  | 0.5x     | 2.5x    |
| 18 | 0.011 s   | 0.031 s   | 0.061 s  | 0.171 s  | 0.254 s  | 0.634 s  | ~5x      | 4.2x    |
| 22 | 0.035 s   | 0.097 s   | 0.096 s  | 0.240 s  | 3.50 s   | 8.90 s   | 2.7x     | 36x     |
| 26 | 0.542 s   | 1.59 s    | 1.51 s   | 4.12 s   | 73.3 s   | 179 s    | 2.8x     | 48x     |
| 28 | 2.29 s    | 6.62 s    | 6.49 s   | 17.0 s   | 320 s    | 753 s    | 2.8x     | 49x     |
| 30 | 10.3 s    | 28.8 s    | 29.2 s   | 81.2 s   | —        | —        | 2.8x     | —       |

bluesv-cpu beats qsim below its ~10 ms thread-startup floor (the
serial-twin dispatch below 2^16 groups paying off), crosses over around
n=18–22, and settles at **~2.8x slower than qsim** for n≥26 — versus the
reference model's ~100x, and down from 3.5–3.7x before the CPU4 tuning
pass (run 1 had n=26 d=10 at 2.23 s; it is now 1.51 s, −32%). Time stays
linear in depth. The n=30 ref points remain skipped via
`--ref-max-nqubits 28` (they'd cost ~20–50 min per repeat and inform
nothing); **bluesv has a real CPU number at the GPU sweep's top size:
n=30 d=10 in 29.2 s.**

## The CPU4 tuning pass, and why ~2.8x is where Numba stops

What landed (all in `bluesv/cpu/kernels.py` / `engine.py`, suite-proven
at every step):

- **Planar re/im arithmetic** (plan lever 1): the sv is viewed as floats
  and the matrix carried as separate real/imag planes, so the AXPY inner
  loop is pure float FMA. `inspect_asm()` on the k=4 kernel shows packed
  ymm `vfmadd231ps` in the AXPY loop — the plan's "AVX" acceptance test —
  though with a scalar remainder, and never zmm (LLVM's 256-bit
  preference on Ice Lake). On its own this was time-neutral; it is the
  enabler for the specializations.
- **k=1..4 specialized kernels** (plan lever 3): constant trip counts let
  LLVM fully unroll the 2^k-wide loops. This is where the time came
  from: per-record at n=26, k=4 52→48 ms, k=2 57→37 ms, k=3 48→44 ms.
  k>4 keeps the generic runtime-k kernel (only reachable with fusion off
  or oversized user gates).
- **Chunk/thread sweep** (plan lever 4): chunk 64/256/1024 within noise;
  20 threads beat 10 physical cores (40 vs 52 ms/record — SMT hides the
  gather latency). Defaults kept.

What was tried and rejected, with measurements (n=26, one k=4 record,
best-of-5; scratchpad spikes `spike4`–`spike7`):

- **Block-contiguous variant** (plan lever 2, SIMD lanes across groups
  for high-bit targets): 180–190 ms vs 45 ms for the AXPY form — the
  planar view makes the block loads stride-2, which LLVM refuses to
  vectorize as interleaved groups here. Same story for math on
  interleaved floats (fmaddsub pattern).
- **Flat prange + per-thread scratch via `get_thread_id`**: 228–241 ms.
- **Fully unrolled complex-scalar dot form**: 95 ms (scalar cmul chains).

Why the remaining ~2.8x is structural for Numba-generated kernels on
this box (10 Ice Lake cores, measured streaming copy 72 GiB/s, in-place
scale pass 7.7 ms per sv):

- qsim's whole per-record cost at n=26 is ~15 ms (0.542 s / 36 records)
  — essentially the in-place-pass bandwidth floor. Our kernel's *data
  movement alone* (the zero-bit-insertion walk plus gather/scatter of
  2^k-strided amplitudes, math deleted) measures **26 ms** per record,
  and the Numba loop shapes that would stream contiguously instead
  devectorize (previous list). The matrix math adds ~20 ms on top
  because the accumulators live in heap scratch the compiler cannot
  register-promote (it must assume they may alias the sv), so every
  AXPY step round-trips L1.
- Closing the last factor needs what qsim ships: hand-written per-layout
  AVX-512 shuffle kernels that deinterleave in registers and keep
  accumulators there. That is exactly the "may not be worth Numba
  contortions" endpoint the plan's CPU4 acceptance anticipated; the
  measurements above are the written case for stopping here.

## Acceptance vs docs/decisions/0003-cpu-numba-avx.md milestones CPU2 and CPU4

- **CPU2, ratio ≤ 1.05 for n ≥ 26, fit slope ~1.00:** yes — ratios
  1.0065 / 1.0017 / 1.0004 (d=10) and 1.0080 / 1.0021 / 1.0005 (d=30);
  slope 1.00001, R² = 1.000000.
- **CPU2, n=26 d=10 best_s ≤ 2.5 s:** yes — 2.23 s at first landing,
  1.51 s after tuning (spike projected ~2.0 s).
- **CPU2, n=30 no longer skipped:** yes — 29.2 s (d=10) / 81.2 s (d=30),
  ratio 1.0004/1.0005 (plan projected ~35 s).
- **CPU4, n=26 d=10 within 1.5x of qsim-cpu:** no — 2.8x. Per the
  plan's alternative acceptance, the written note above documents why
  the remaining gap is structural for Numba-generated kernels (movement
  floor of the gather shape alone exceeds qsim's whole per-record time;
  the shapes that would fix it devectorize), with the measurements that
  ground it.

## Takeaways

1. qsim's CPU backend has the same clean memory story as its
   cuStateVec backend: exactly one state vector, ~3 MiB fixed overhead.
2. **bluesv now has a CPU number to put next to it**: `bluesv.cpu` holds
   exactly one state vector too (slope 1.00001, +3.3 MiB) and runs
   ~2.8x slower than qsim-cpu at n≥26 — down from the reference model's
   ~7 sv / ~100x. The ref numbers above remain what they always were:
   a characterization of the auditable oracle, not an engine.
3. `benchmarks/summarize_randcirc_mem.py` consumes the CPU JSON as-is
   (its prose says "GPU" but the numbers are backend-agnostic).

## Reproduce

```
PYTHONPATH=. python benchmarks/randcirc_mem_cpu.py \
    --nqubits 10 14 18 22 26 28 30 --depths 10 30 --repeats 2 \
    --ref-max-nqubits 28 --timeout 7200 \
    --out benchmarks/data/randcirc_mem_cpu.json
```

or, detached, through the launcher (it cds to the repo itself):

```
nohup bash <repo>/benchmarks/run_randcirc_mem_cpu_sweep.sh &
```

The launcher forwards extra flags (argparse keeps the last occurrence),
which is how run 2 skipped the slow ref column:

```
nohup bash <repo>/benchmarks/run_randcirc_mem_cpu_sweep.sh \
    --backends bluesv-cpu qsim-cpu --out benchmarks/data/randcirc_mem_cpu_v2.json &
```
