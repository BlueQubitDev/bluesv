# Random-circuit CPU benchmark: bluesv vs qsim on AVX2 kernels, 1 to 20 threads

**Date:** 2026-09-17 · **Machine:** Xeon Platinum 8370C (10 Ice
Lake cores x SMT2 = 20 CPUs, 157 GiB RAM) · **Script:**
`benchmarks/randcirc_mem_cpu.py` · **Data:**
`benchmarks/data/randcirc_cpu_threads_avx2.json` (n=24, 26, 28, depth 10,
threads 1, 2, 4, 8, 10, 16, 20, 3 repeats),
`benchmarks/data/randcirc_cpu_threads_avx2_n28d30.json` (n=28, depth 30,
threads 10 and 20) · **Plots:**
`benchmarks/plots/randcirc_cpu_threads_avx2_*.png`, drawn from those files by
`benchmarks/plot_randcirc_cpu_threads_avx2.py` (no number in a figure is
typed by hand) · **Previous edition:**
`docs/RESULTS_randcirc_mem_native_cpu.md` (AVX-512 kernels, 20 threads).

This is the fourth edition of the CPU random-circuit sweep and the first
that varies the thread count. The previous edition compared bluesv's C++
AVX-512 kernels against qsim-cpu's AVX-512 build at the full 20 threads.
Here both engines are forced onto their AVX2 kernels (bluesv's AVX2+FMA
instance of the same kernels, ADR 0005; qsim's `qsim_avx2` module) and
the thread count is swept from 1 to 20, so the comparison is
kernel-for-kernel at every level of parallelism and shows how each engine
scales across the 10 physical cores and whether SMT helps either. Same
circuits (random U3 + brickwork CZ), same lowering and `bluesv.fusion`
at cap 4, complex64, `best_s` = fastest of 3 repeats, simulation only.

## Method

Unchanged from the previous editions except for the two forcings and the
thread loop: each (backend, n, depth, threads) point runs in its own forked
child; peak RSS is still recorded but is not the subject here.

- **bluesv-cpu on AVX2:** the extension `bluesv.cpu._native` carries an
  AVX-512 and an AVX2+FMA instance of the same kernels and picks one at
  import, `BLUESV_CPU_ISA=avx512|avx2` overriding the choice (ADR 0005,
  `bluesv/cpu/engine.py`). The sweep's `pin_child` sets
  `BLUESV_CPU_ISA=avx2` (`--bluesv-isa avx2`) and
  `BLUESV_CPU_THREADS=T` (`--threads`) in the child before `bluesv.cpu`
  is imported, and records `bluesv.cpu.ISA` as the record's `isa`.
- **qsim-cpu on AVX2:** `qsimcirq/__init__.py` calls
  `qsim_decide.detect_instructions()` once at import and loads
  `qsim_avx512`, `qsim_avx2`, `qsim_sse` or `qsim_basic` for the codes 0,
  1, 2, else. `pin_child` installs a stub `qsimcirq.qsim_decide` module in
  `sys.modules` whose `detect_instructions` returns 1 before
  `import qsimcirq` (`--qsim-kernel avx2`), so `QSimSimulator` is backed
  by `qsim_avx2`; `cpu_threads=T` sets the thread count, and the record's
  `isa` is read back from `qsimcirq.qsim.__name__`.
- Correctness with both engines on AVX2, n=10 d=10 complex64, 1 thread:
  fidelity 0.99999999999972, max|Δ| 5.48e-08 (float32 rounding), from
  the `checks` block of the data file.
- Both forcings are checked, not assumed: `assert_isa` raises if the
  engine reports an ISA other than the one requested, and `pin_child`
  refuses to run in a process that already imported either engine.
- Each record carries `threads` and `isa` alongside the fields of the
  previous editions, so every point on the plots is keyed by the same
  (backend, n, depth, threads) it was measured at.

## Wall clock vs threads

![best_s vs threads, log-log, bluesv solid and qsim dashed, one colour per n](../benchmarks/plots/randcirc_cpu_threads_avx2_walltime.png)

Six near-parallel lines up to 8 threads, then a knee at 10.
Single-threaded, bluesv-cpu does n=28 d=10 in 20.7 s against qsim-cpu's
33.9 s (n=26: 4.71 s vs 8.05 s; n=24: 1.06 s vs 1.82 s); at 10 threads
the same points are 2.59 s vs 3.98 s, 0.587 s vs 0.930 s and 0.133 s vs
0.219 s. Past 10 the solid (bluesv) lines go flat or bend up, the dashed
(qsim) lines keep drifting down a little, and qsim at n=24 jumps to
0.391 s at 20 threads, 1.8x its 10-thread time.

## Ratio and parallel speedup

![Left: bluesv/qsim ratio vs threads per n; right: speedup best_s(1)/best_s(T) with the ideal line and the physical-core mark](../benchmarks/plots/randcirc_cpu_threads_avx2_ratio.png)

**Ratio (left).** bluesv is faster than qsim at every thread count and
every n. The gap is widest with few threads: at 1 thread the ratio is
0.58 at n=24, 0.59 at n=26 and 0.61 at n=28, and it rises slowly and
monotonically with the thread count, to 0.61, 0.63 and 0.65 at 10
threads and 0.70, 0.74 and 0.76 at 16. At 20 threads it is 0.71 at
n=26 and 0.71 at n=28; the 0.41 at n=24 is not bluesv getting faster
but qsim's 20-thread outlier (below). Read this as a per-amplitude
compute advantage that counts for most when one core does all the work
and is diluted as more cores share the same DRAM bandwidth. The two
n=28 d=30 points (distinct marker on the ratio panel) tell the same
story: 0.575 at 10 threads, 0.658 at 20, because qsim alone gains from
SMT there (11.57 s to 10.18 s) while bluesv stays at 6.65-6.70 s.

**Speedup (right).** Up to the 10 physical cores both engines scale
almost ideally and almost identically: at 10 threads bluesv reaches
8.0x at all three n and qsim 8.3x, 8.7x and 8.5x, both hugging the
dotted ideal line to 4 threads and losing ~15-20% by 10. The two SMT
regimes then separate. qsim keeps a little from the second hardware
thread: 9.7x at n=26 and 9.2x at n=28 with 20 threads, i.e. 12% and 8%
over its 10-thread time. bluesv gets nothing from SMT: 8.05x and 7.9x
at 20 threads, within 1% of its 10-thread values, and it is actually
slower at 16 threads than at 10 by 14-16% at every n (6.9x, 7.0x,
7.0x). The likely reason is the static partition in `parallel_for`
(`bluesv/cpu/native/common.cpp`: one contiguous equal share per thread):
with 16 threads on 10 SMT2 cores, 12 threads pair up on 6 cores at
roughly half speed while 4 have a core to themselves, and the run ends
when the slow ones do. At 20 threads every core is paired, the shares
are balanced again, and bluesv recovers its 10-thread time. qsim's loops
do not show the dip. Each engine therefore saturates at 10 threads,
qsim with a small SMT bonus on top and bluesv with a dip in between.

## Against the AVX-512 edition

The previous edition ran both engines on their AVX-512 kernels at 20
threads and found bluesv/qsim = 0.72 at n=24, 0.68 at n=26 and 0.68 at
n=28 (the hollow diamonds on the ratio panel, read from
`benchmarks/data/randcirc_mem_cpu_native.json`). On AVX2 at 20 threads
the ratio is 0.71 at both n=26 and n=28 (0.70 at n=24 taking the
16-thread point in place of qsim's outlier): the same 0.7, within the
day-to-day noise the previous edition documented. The kernel width
moves the absolute times, both engines being 1.6-1.7x slower on AVX2 at
20 threads (bluesv n=28: 2.62 s vs 1.53 s; qsim: 3.68 s vs 2.26 s), but
not the relative standing at full thread count. The previous edition's
N2 point, n=28 d=30 at 20 threads, reads 4.20 s vs 6.54 s (0.64) on
AVX-512 and 6.70 s vs 10.18 s (0.66) here on AVX2; at 10 threads the
AVX2 ratio is 0.575, which would have met the N2 target of 0.5x no
better than AVX-512 did. Where AVX2 does change
the picture is at low thread counts, where the ratio drops to
0.58-0.61 and the sweep has no AVX-512 counterpart yet.

## Takeaways

1. Kernel-for-kernel on AVX2, bluesv-cpu is 1.6-1.7x faster than
   qsim-cpu single-threaded and 1.4x faster at the box's full 20
   threads, with the ratio rising smoothly in between; the 20-thread
   ratio matches the AVX-512 edition's 0.7.
   **Caveat (2026-09-30):** qsim ran here at
   `max_fused_gate_size=4`, its slowest setting at low thread counts. On
   one Intel core, qsim takes 16.0 s at f=4 but 10.7 s at f=3, and against
   f=3 bluesv (then cap 4) was only 0.84x (brickwork) and 0.99x (H/RZ/CNOT);
   `benchmarks/zen3_avx2/data/sweep_icelake_large.jsonl` (shared
   workspace, not in git). qsim's best f is
   2-3 at 1-4 threads and 4 from about 8 threads. Compare against the best
   of f=2/3/4.
2. Both engines scale the same way to the 10 physical cores (8.0x vs
   8.3-8.7x). SMT is worth 8-12% to qsim and nothing to bluesv, whose
   static partition also costs it 14-16% at the unbalanced 16-thread
   point. A dynamic or core-count-aware partition in the pool would
   remove the dip and might collect qsim's SMT bonus.
3. Two points in the data are outliers rather than trends: qsim at
   n=24 with 20 threads (best 0.391 s, repeats 0.46, 0.39 and 0.52 s
   against 0.22 s at 10 and 16 threads) and, more mildly, a >15%
   spread across repeats at n=24 for both engines above 10 threads. The
   n=24 state vector is 128 MiB and the runs are ~0.15 s, where thread
   start-up and placement noise are a visible fraction; n=26 and n=28
   show none of it.

## Reproduce

```
PYTHONPATH=. python benchmarks/randcirc_mem_cpu.py \
    --nqubits 24 26 28 --depths 10 --backends bluesv-cpu qsim-cpu \
    --threads 1 2 4 8 10 16 20 --bluesv-isa avx2 --qsim-kernel avx2 \
    --repeats 3 --out benchmarks/data/randcirc_cpu_threads_avx2.json
PYTHONPATH=. python benchmarks/randcirc_mem_cpu.py \
    --nqubits 28 --depths 30 --backends bluesv-cpu qsim-cpu \
    --threads 10 20 --bluesv-isa avx2 --qsim-kernel avx2 \
    --repeats 3 --out benchmarks/data/randcirc_cpu_threads_avx2_n28d30.json
python benchmarks/plot_randcirc_cpu_threads_avx2.py   # -> benchmarks/plots/randcirc_cpu_threads_avx2_*.png
```
