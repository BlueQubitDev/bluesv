# Random-circuit CPU benchmark: the native C++ AVX-512 engine vs qsim

**Date:** 2026-09-04 · **Machine:** Xeon Platinum 8370C (10 Ice
Lake cores x SMT2 = 20 CPUs, AVX-512 clock ~2.3 GHz, L2 1.25 MiB/core,
157 GiB RAM) · **Script:** `benchmarks/randcirc_mem_cpu.py` ·
**Data:** `benchmarks/data/randcirc_mem_cpu_native.json` (n=20..28, 3
repeats), `benchmarks/data/randcirc_mem_cpu_native_n30.json` (n=30, 2
repeats), `benchmarks/data/native_bench_n26.json` (per-record bench) ·
**Plots:** `benchmarks/plots/randcirc_cpu_native_*.png`,
`benchmarks/plots/native_bench_n26_per_record.png`, drawn from those
files by `benchmarks/plot_randcirc_mem_cpu_native.py` and
`benchmarks/plot_native_bench_n26.py` (no number in a figure is typed by
hand)

This is the third edition of the CPU random-circuit sweep. The first
(`docs/RESULTS_randcirc_mem_cpu.md`, 2026-09-01) ran bluesv's NumPy reference
model; the second added the Numba engine, which held one state vector but
settled at ~2.8x slower than qsim-cpu. This edition replaces the hot path
with the C++ engine: AVX-512 intrinsics kernels for
k=1..4 behind the same `CpuStateVec` surface, a persistent thread pool,
and L2 cache blocking of runs of low-qubit fused records. Same circuits
(random U3 + brickwork CZ), same lowering and `bluesv.fusion` at cap 4,
same ruler (peak host RSS / one complex64 state vector).

## What changed in the engine

- **Kernels** (`bluesv/cpu/native/kernels.cpp`, ~470 lines, built with
  the zig 0.16 toolchain on the volume): one templated block kernel per
  (high-target count, low-target count). The 8 complex64 lanes of a zmm
  cover sv bits 0..2; targets on those bits are handled with in-register
  permutes, higher targets with the strided zero-bit-insertion walk,
  low controls with a store mask. The all-high path uses a 2 KiB scalar
  coefficient table with one 64-bit broadcast per two FMAs.
- **Blocking** (`apply_run` + `bluesv/cpu/schedule.py`): fused records
  whose bits are all below 16 are hoisted past disjoint-qubit records
  into runs and applied chunk by chunk (2^16 amplitudes = 512 KiB, L2
  resident), every record per chunk before the next chunk. On these
  circuits 56 of 96–104 records at d=30 go into 8 runs of length 2–16.
- **Fallbacks:** without the extension, or without AVX-512, or for k > 4,
  the Numba kernels run unchanged; `BLUESV_CPU_NATIVE=0` forces them.

## Method

Unchanged from the previous editions: each (backend, n, depth) point in
its own forked child; peak RSS polled every ~1 ms minus a pre-setup
baseline, `ru_maxrss` as a cross-check; complex64, fusion cap 4; qsim-cpu
is `qsimcirq.QSimSimulator(cpu_threads=20)`; bluesv-cpu is
`CpuStateVec.apply_records` over the fused record list. `best_s` is the
fastest repeat, simulation only (state-vector init plus all records).
Versions: numpy 1.26.4, cirq 1.4.1, qsimcirq 0.17.0, clang 21 (zig
0.16), pybind11 2.13.6.

## Correctness

bluesv-cpu vs qsim-cpu at n=10, d=10, complex64: fidelity = 1.000000000000,
max|Δ| = 7.14e-08 (float32 rounding). Independently, the native kernels
are checked against `bluesv.ref` by `bluesv/cpu/native/check.py` (412
single-record cases and 144 chunked-run cases, both dtypes, every k and
low/high/mixed target and control layout; worst max|Δ| 4.4e-8 complex64,
9.3e-17 complex128) and by the differential suite (`pytest -k cpu`: 1048
passed).

## Peak memory

`ratio` = (peak RSS − baseline) / (2^n × 8 bytes). One state vector
throughout, as before; the n ≤ 22 excess is the fixed ~4 MiB of module
and pool overhead against a small sv.

![Peak memory ratio vs n, bluesv-cpu and qsim-cpu, d=10](benchmarks/plots/randcirc_cpu_native_memory.png)

The axis is `ratio − 1` on a log scale, labelled as the ratio, so one
state vector is the floor and the dotted line is two. Both backends fall
as a straight line, i.e. a fixed overhead divided by 2^n, bluesv with
about twice qsim's excess and neither anywhere near a second vector.
Points are the d=10 records; d=30 is marginally higher at every n.

## Wall clock (the headline)

`best_s`, simulation only. The Numba column is the previous edition's run
`20260901-223140` on the same machine type.

![Wall clock vs n, log scale, with native/qsim and native/Numba ratios](benchmarks/plots/randcirc_cpu_native_walltime.png)

Top: `best_s` on a log axis, six near-parallel lines. Bottom: the
native/qsim and native/Numba ratios at each n, computed from the same
`best_s` values.

bluesv-cpu is now faster than qsim-cpu at every size, by 1.45–1.55x for
n ≥ 24, and 4.1–4.3x faster than its own Numba predecessor. Time stays
linear in depth and in 2^n. At the GPU sweep's top size, n=30 d=10 runs
in 6.9 s on this 10-core box (qsim 9.9 s, Numba 29.2 s).

## Where the time goes, and why it is 0.65x and not 0.5x

Per fused record at n=26 complex64, 20 threads, `bluesv/cpu/native/bench.py`
(median of 5), the qsim bar being its n=26 d=10 `best_s` over the 36
fused records:

![Per fused record ms at n=26: DRAM floor, native k=1/2/4 streaming and L2-blocked, qsim-cpu](benchmarks/plots/native_bench_n26_per_record.png)

**Caveat on this figure.** It was re-measured on 2026-09-07 so that it
could be drawn from a saved JSON (`bench.py` gained `--json`, a k=2 case
and the threaded scale-pass case for this). On that day the same VM
type delivered ~1.6x less DRAM bandwidth than on 2026-09-04: the scale
pass measured 15.3 ms against the 9.4 ms the text below quotes, and
every streaming bar moved with it, while the L2-blocked bars, which do
not touch DRAM, stayed within 15% of the 09-04 values. Read the figure
for the ratios, which held: k=1, k=2 and all-high k=4 sit at or just
under the floor, qsim at ~1.4–1.55x the floor, a blocked k=2 record at
~0.3x, a blocked k=4 record at ~0.65x. One difference is not explained
by bandwidth: the mixed-target k=4 case (0,1,2,25) now costs the same as
the all-high case rather than 1.4x more. The same-day sweep
(`benchmarks/data/randcirc_mem_cpu_native_n26d10_20260907.json`) gave
native/qsim 0.56x at n=26 d=10, better than the 09-04 figure because the
lower bandwidth hurts qsim's extra passes more.

The kernel-only lever the plan called "the language argument" is fully
cashed: a k=4 record streams at the DRAM floor, where qsim spends 1.55x
the floor. The second lever, blocking, only pays for k ≤ 3: an L2-resident
k=2 record costs 2.3x less than a streaming one, but an L2-resident k=4
record costs the same 9 ms because it is compute-bound (16 complex
multiply-accumulates per amplitude at ~2.3 GHz AVX-512 clock on 10 cores;
measured 140 ns per 16-vector group against a 132 ns port budget). Since
fusion at cap 4 turns these circuits into 94–98% k=4 records, blocking
contributes only the ~5% seen between N1 and N2 at n=26 d=10 (0.467 →
0.356 s came mostly from the coefficient-table fix, see below).

Things measured and rejected on the way:
software prefetch (no gain; NTA hints −50%); chunk sizes 2^15 and 2^17
(flat); fusion cap 3 or 2 instead of 4 (1.3x and 2.3x slower); 10 vs 20
threads (20 wins everywhere). The one fix that mattered after N1: the
all-high k=4 path originally read a 32 KiB per-lane coefficient table per
8-amplitude block, overflowing L1D and pinning the kernel at 11.6 ms
regardless of where the sv lived; the 2 KiB scalar table with broadcasts
brought it to the floor (9.0 ms) and in-L2 k=4 from 125 to 86 µs at n=16.

## Acceptance vs the N1/N2 milestones

- **N1** (n=26 k=4 ≤ 10 ms; n=26 d=10 ≤ 0.40 s): met after the table fix
  (9.0 ms; 0.356 s), though the plan's targets were set against a 5.7 ms
  floor on a different CPU — on this box the floor is 9.4 ms.
- **N2** (n=28 d=30 ≤ 0.5x qsim; no regression at n ≤ 22): **not met on
  the ratio, 0.64x** (4.20 s vs 6.54 s); no regression at n ≤ 22.
- **N3** (bit permutation to make more records blockable) has no
  headroom for these circuits: a blockable k=4 record already costs the
  same as a streaming one. It would only matter for circuits fused to
  k ≤ 3, or on a machine with more cores per unit of DRAM bandwidth.

## Takeaways

1. bluesv now has a CPU engine that is faster than qsim-cpu at every
   size tested, 1.5x at n ≥ 24, holding exactly one state vector.
2. The k=4 fused record is at the hardware limit on both axes on this
   box: DRAM floor when streaming, FMA port budget when L2-resident.
   Further CPU speedups need fewer flops per amplitude (exploiting gate
   structure within a fused record, or diagonal/permutation fast paths),
   not better memory traffic.
3. The Numba engine remains as the no-toolchain fallback and is 4x
   slower; the AVX2 object for non-AVX-512 machine types (N4) is not
   built yet, those boxes fall back to Numba.

## Reproduce

```
export PATH=/path/to/workspace/.local/bin:$PATH   # zig-backed c++
bash bluesv/cpu/native/build.sh                 # ~50 s, writes bluesv/cpu/_native*.so
python bluesv/cpu/native/check.py               # 412 + 144 cases vs bluesv.ref
python bluesv/cpu/native/bench.py 26 20 --json benchmarks/data/native_bench_n26.json
PYTHONPATH=. python benchmarks/randcirc_mem_cpu.py \
    --nqubits 20 22 24 26 28 --depths 10 30 --backends bluesv-cpu qsim-cpu \
    --repeats 3 --out benchmarks/data/randcirc_mem_cpu_native.json
python benchmarks/plot_randcirc_mem_cpu_native.py   # -> benchmarks/plots/randcirc_cpu_native_*.png
python benchmarks/plot_native_bench_n26.py          # -> benchmarks/plots/native_bench_n26_per_record.png
```
