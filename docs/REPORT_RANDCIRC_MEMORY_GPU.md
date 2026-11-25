# bluesv vs qsim-cuStateVec — reading the memory sweep figures

Figure companion to [`docs/RESULTS_bluesv_vs_qsimcusv_memory_gpu.md`](RESULTS_bluesv_vs_qsimcusv_memory_gpu.md),
which holds the method, the correctness argument and the full tables. This file
explains what the four plots show and what each one settles.

Data: `benchmarks/data/randcirc_mem.json` — 112 points, 84 ran, one fresh
process each, on an NVIDIA A100 80GB PCIe (79.14 GiB usable, 108 SMs). Grid:
n ∈ {10, 14, 18, 22, 26, 28, 30} × depth ∈ {10, 30, 50, 100} × {bluesv,
qsim-cusv} × {complex64, complex128}. Circuits are `depth` repetitions of
(random U3 on every qubit + brickwork CZ), seed 1234; both backends see the
identical gate list at their own default fusion cap of 4.

Regenerate the figures with:

```bash
python benchmarks/plot_randcirc_mem.py benchmarks/data/randcirc_mem.json
```

The PNGs are gitignored (`benchmarks/data/.gitignore` ignores the whole
directory), so this repo never accumulates stale binaries. The embeds below
point at `benchmarks/data/plots/` and render once the figures have been
regenerated locally.

---

## The question, in one sentence

Does each simulator hold **one** state vector, or does it silently keep two?

The floor for one vector is `2**n * amp_bytes` — 8 bytes per amplitude in
complex64, 16 in complex128. A simulator that ping-pongs between two device
buffers, or keeps the result resident while building the next one, sits at 2x
that floor and costs you exactly one qubit of headroom. At n=30 complex128 that
is 16 GiB versus 32 GiB. Wall clock is the footnote; the fit slope is the
deliverable.

---

## Figure 1 — peak memory against the floor

![Peak GPU memory vs the single-state-vector floor](../benchmarks/data/plots/mem_peak.png)

Peak is device-wide `total - free` from `cudaMemGetInfo`, sampled every
millisecond, minus a baseline taken right after CUDA context creation (426 MiB).
Device-wide on purpose: bluesv allocates through CuPy's pool while qsim's
cuStateVec backend calls `cudaMalloc` from C++, where no CuPy statistic can
reach it. Memory turned out to be depth-independent (spread 0.0 MiB across all
four depths at every point), so each marker is the median over depths. The two
dashed guides are the complex64 and complex128 floors.

Two regimes, and the elbow between them is the whole plot:

* **Left of n≈22** the curves are flat. The state vector is 8 KiB at n=10; what
  you are seeing is the fixed library cost — loaded kernel modules and
  workspaces — and nothing about the vector at all. bluesv sits at 22 MiB
  (18 MiB of that is the handle workspace it allocates by construction,
  `bluesv/gpu/handle.py:39`), qsim at 38 MiB.
* **Right of n≈22** all three lines converge onto their floors and run parallel
  to them. Each doubling of n doubles the peak, exactly. bluesv c128 tracks the
  16-byte floor, bluesv c64 and qsim c64 both track the 8-byte one — which is
  why those two lines sit on top of each other from n=26 on, separated only by
  the 16 MiB of extra fixed cost qsim carries.

At the right edge: bluesv c64 **8.0215 GiB** and qsim c64 **8.0371 GiB** against
an 8.0000 GiB floor; bluesv c128 **16.0215 GiB** against 16.0000. No backend
allocated a second vector at any point in the grid. CuPy's own pool peak,
recorded alongside as a cross-check, agrees with the device-wide number for
bluesv to within 4 MiB (8.018 / 16.018 GiB at n=30), so the device-wide ruler is
not inventing headroom.

## Figure 2 — the verdict, as a ratio

![Peak memory as a multiple of one state vector](../benchmarks/data/plots/mem_ratio.png)

The same data divided by the floor, on a log axis, with the two lines that
matter drawn in: **a=1** (one state vector) and **a=2** (double-buffered).

At n=10 the ratios are in the thousands — that number is about the library, not
about the simulator's buffering, which is exactly why the fit in the corner is
restricted to n ≥ 22. Below that the constant exceeds the vector and the slope
is unidentifiable. The ordering on the left is also an artifact of the same
constant: c128 looks "better" than c64 only because it is dividing the same
22 MiB by a floor twice as large.

From n=26 the three curves collapse onto a=1 and stay there. The least-squares
fit `peak = a·2ⁿ·amp_bytes + c` over n ≥ 22:

| backend | dtype | slope a | intercept c | R² | verdict |
|---|---|---|---|---|---|
| bluesv | complex128 | 1.00000 | +22.0 MiB | 1.000000 | **exactly one state vector** |
| bluesv | complex64 | 1.00000 | +22.0 MiB | 1.000000 | **exactly one state vector** |
| qsim-cusv | complex64 | 1.00000 | +38.0 MiB | 1.000000 | **exactly one state vector** |

R² = 1.000000 on all three: the model is a slope plus a constant and there is
nothing else in the measurement. Both simulators pass. The difference between
them is a 16 MiB constant, which is real but does not scale — it is worth
noticing at n=10 and worth nothing at n=30.

**What this buys, in qubits.** On this card's 79.14 GiB, with a=1 and a 22 MiB
constant, bluesv fits n=33 in complex64 (64 GiB) and n=32 in complex128. A
double-buffered simulator with the same kernels would top out at n=32 and n=31.
The 16 GiB complex128 run at n=30 that this sweep actually performed would have
needed 32 GiB.

**qsim complex128 is not in these figures** because it cannot run: qsimcirq
0.15.0 is single-precision by construction, not by configuration — `np.complex64`
is hardcoded through `qsim_simulator.py` and the `qsim_gpu` / `qsim_custatevec`
extensions are built for `float`. All 28 such points are recorded in the JSON
with `status="skipped"` and that reason rather than being dropped.

## Figure 3 — wall clock, one panel per depth

![Wall clock, one panel per depth](../benchmarks/data/plots/time.png)

Best of 2 runs, log scale, axes shared across all four panels so the panels can
be compared directly. This is the secondary metric — same end-to-end framing as
`benchmarks/qaoa_vs_qsim.py`, not a kernel comparison.

* **qsim's curve is flat until n≈22 in every panel.** That plateau is per-run
  host cost — 5.4 ms at n=10 depth=10, where bluesv is at 0.7 ms. It is fixed
  overhead, not work, and it is what makes the small-n gap look dramatic.
* **Past n=22 everything becomes bandwidth.** All three lines straighten out
  and gain a factor of ~4 per 2 qubits (2x the vector, 2x the CZ layers' worth
  of touches).
* **bluesv c128 costs almost exactly 2x bluesv c64** once the vector dominates:
  14.2305 s vs 7.0528 s at n=30 depth=100, a ratio of 2.02, and the same 2.00
  at n=26 and n=28. Twice the bytes, twice the time — the double-precision path
  is memory-bound, not arithmetic-bound.
* **The panels are not a constant offset apart, and that is the tell.** From
  depth 10 to depth 100 at n=30, bluesv grows 9.8x — linear in depth, as it
  should be — while qsim grows only 2.15x, because most of its depth-10 time
  was never depth-dependent to begin with. Figure 4's shape follows from this.

### Splitting each curve into fixed cost and per-depth work

Time is linear in depth to within a percent at every n, so a 4-point
least-squares fit over depth separates the two:

| series | n | per depth unit (s) | fixed cost (s) |
|---|---|---|---|
| bluesv c64 | 26 | 0.003771 | 0.0008 |
| bluesv c64 | 28 | 0.016282 | 0.0033 |
| bluesv c64 | 30 | 0.070386 | 0.0134 |
| bluesv c128 | 30 | 0.142118 | 0.0150 |
| qsim-cusv c64 | 26 | 0.003649 | 0.2767 |
| qsim-cusv c64 | 28 | 0.013791 | 1.0203 |
| qsim-cusv c64 | 30 | 0.057904 | 3.9970 |

Two things fall out, and neither is visible in the raw table:

* **qsim's fixed cost scales with the state vector, at a suspiciously constant
  rate.** 0.017 s at n=22, 0.277 at n=26, 1.020 at n=28, 3.997 at n=30 — that
  is 1.94, 2.10 and 2.15 GB/s of state-vector bytes per second of fixed cost,
  flat across a 256x range of sizes. Something in qsim's setup is moving the
  whole vector at PCIe-copy speed once per run (a host-side initial-state copy
  is the obvious candidate, given `qsim_simulator.py` materialises a
  `np.complex64` `initial_state`), but this sweep does not instrument it, so
  that is a hypothesis about the mechanism, not a measurement of it. bluesv's
  fixed cost over the same range is 0.8 ms → 13 ms.
* **Per depth unit, qsim is the faster of the two at large n** — 0.0579 s vs
  bluesv's 0.0704 s at n=30, i.e. bluesv pays 22% more for the same layer of
  work. At n=26 they are within 3%. So bluesv's advantage in Figure 4 is the
  fixed cost, and the two lines would cross at extrapolated depth ≈ 320 at
  n=30, well outside this grid.

The c128/c64 factor survives the decomposition: 0.1421 vs 0.0704 s per depth
unit at n=30 is the same 2.02x as the raw wall clock.

## Figure 4 — the speed ratio, and where it comes from

![bluesv c64 speedup over qsim-cusv c64](../benchmarks/data/plots/speedup.png)

`qsim time / bluesv time`, one line per depth in an ordered blue ramp; above the
dashed line bluesv is faster. Note this is the **reciprocal** of the
`bluesv c64 / qsim` column in the results table — 0.72x there is 1.39x here.

bluesv c64 is ahead at all 28 comparable points, from **11.9x** (n=22, depth 10)
down to **1.39x** (n=30, depth 100). The shape says why:

* **Depth ordering is monotone** — the lightest line (depth 10) is highest
  everywhere, the darkest (depth 100) lowest. A shallow circuit is mostly
  fixed cost, and bluesv's fixed cost is the smaller one, so the shallower the
  circuit the more of the ratio is overhead rather than kernels.
* **The ratio decays with n** on every depth line, collapsing after n=22 as the
  state vector starts to dominate the fixed cost. At n=30: 6.34x, 2.73x, 1.94x,
  1.39x for depths 10, 30, 50, 100.
* **The depth-10 spike at n=22** (11.9x) is the least trustworthy point on the
  figure: 2.2 ms against 26.2 ms, both small enough that a best-of-2 is measuring
  scheduling noise as much as anything. Read the trend, not that vertex.

The honest reading, given the decomposition above: **this figure is a picture of
fixed cost, not of kernels.** bluesv wins every point because it starts a run
for ~13 ms where qsim spends ~4 s at n=30, and the ratio decays toward 1 as
depth buys enough real work to dilute that. Per unit of actual circuit depth
qsim is 22% ahead at n=30. Both statements are true and they are about different
things: 1.39x at depth 100 is what a user of this workload gets, and it is a
genuine end-to-end win, but it should not be read as bluesv's kernels being
faster here.

That is not in tension with [`docs/RESULTS_benchmarks_gpu.md`](RESULTS_benchmarks_gpu.md),
where the 8.26x QAOA loss the pre-fusion bluesv took is closed and bluesv now
runs ahead of a qsim allowed its own best fusion cap — different circuit family,
and both backends here run at their own default fusion cap of 4, so the
per-depth gap is a fusion-and-kernel result on random U3+CZ specifically, not a
general kernel verdict. The kernel-level comparison with nothing in the way is
`qaoa_vs_custatevec.py`'s 1.01x on the identical op list.

---

## What the four figures settle, together

1. Both simulators hold **exactly one state vector** (a = 1.00000, R² = 1.000000
   for all three runnable series). Neither double-buffers. Figures 1 and 2.
2. The only durable difference in memory is a **fixed 22 MiB vs 38 MiB**
   library constant, which is invisible past n≈24. Figure 2.
3. bluesv's headroom on an 80 GiB A100 is **n=33 complex64 / n=32 complex128** —
   one qubit more than the same kernels would reach if they double-buffered.
4. bluesv c64 is faster at all 28 comparable points, 11.9x down to **1.39x**,
   but the win is **fixed cost**: qsim carries a per-run setup cost proportional
   to the state vector (~2 GB/s of it, 4.0 s at n=30) where bluesv carries
   13 ms. Per unit of circuit depth qsim is 22% faster at n=30. Figures 3 and 4.
5. bluesv c128 costs exactly 2x c64 in time and 2x in memory — bandwidth-bound
   in both, as it should be.
6. qsim-cuStateVec **cannot be measured in double precision at all** in this
   image — a limitation of qsimcirq 0.15.0, recorded rather than worked around.

Correctness is established separately and is not in these figures: GPU fidelity
1.000000000000 vs qsim-cusv for both bluesv dtypes at n=10, plus a CPU
cross-check against `cirq.Simulator` at 1.000000000000000. See the results file.
