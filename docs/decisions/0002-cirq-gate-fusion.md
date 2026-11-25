# 2. Automatic gate fusion in `bluesv.cirqsim.CirqRunner`

> Moved verbatim from `docs/PLAN_cirq_gate_fusion.md` into the decision log on
> 2026-09-10; only this header block was added. Unlike a frozen record, this
> plan was maintained in place while it lived in `docs/`: §3.4b (F0.5 cluster
> merging) and §3.4c (F3 commutation-aware absorption) were appended as those
> stages landed. It is frozen from here on;
> further fusion decisions get their own record.

- **Date:** 2026-08-11 (F0–F1 and cluster merging);
  last amended 2026-08-19 (F3)
- **Status:** Accepted — F0, F1, F0.5 and F3 landed; qft went from 1.18x to
  0.71x of qsim-cusv (see `docs/RESULTS_benchmarks_gpu.md`, "Fusion verdict")
- **Follows:** [0001](0001-custatevec-from-scratch.md) (§1.1 and §6a: fusion
  is the caller's job in the cuStateVec model)
- **Followed by:** [0003](0003-cpu-numba-avx.md) (reuses `bluesv.fusion`
  as-is for the CPU engine)

Companions: `0001-custatevec-from-scratch.md` (§1.1 and §6a — why fusion is the
caller's job in the cuStateVec model), `docs/RESULTS_benchmarks_gpu.md` (C3 table and the
k-sweep this plan's fusion cap is derived from), `bluesv/cirqsim.py` (the code
this plan changes).

## 1. Why, and why now

`CirqRunner` currently lowers **one Cirq operation to one `apply_matrix`
call** (`cirqsim.py` module docstring says so explicitly: "There is no gate
fusion and no circuit IR"). qsimcirq with cuStateVec does not work this way: it
greedily fuses neighboring gates into dense k-qubit unitaries before calling
the library, so a 220-op QFT reaches the GPU as a few dozen 2–4-qubit gates.

The C3 table shows we beat qsim-cusv on all nine workloads *without* fusion —
but only because at 20 qubits (8 MiB state vector) the benchmark measures
per-call host overhead, where M3 got us to ~16 µs/call. That advantage
inverts at scale:

* Each `apply_matrix` call is one full read+write pass over the state vector.
  At n=30 a pass costs ~21 ms; qaoa's 610 ops would take ~13 s where a fused
  qsim run does ~3–4× fewer passes.
* Fusion is therefore not an overhead optimization; it is a **bandwidth**
  optimization: fusing g gates on ≤k qubits into one gate divides SV passes
  by g. The per-gate matrix grows, but the k-sweep in `docs/RESULTS_benchmarks_gpu.md`
  shows our `apply_matrix` holds 78–84 % of peak through k=4 — so passes
  saved are pure profit up to the cap.

Goal: **performance parity with (and beyond) fused qsimcirq/cuStateVec in
circuit mode at any qubit count**, keeping the cuStateVec division of labour —
fusion lives in the caller (`CirqRunner.compile`), and `bluesv.gpu`'s API is
untouched.

## 2. Success criteria

| | criterion |
|---|---|
| **F-C1** | correctness: with fusion on, `CirqRunner` state vectors still match `cirq.Simulator` to precision tolerance on every existing `test_cirqsim.py` circuit, plus new randomized circuits designed to stress cluster boundaries; `simon`'s post-processing still passes; the full suite (currently 1629 tests) stays green |
| **F-C2** | the compiled op count drops materially on the dense workloads: qft/iqft, qaoa, quantum_volume, random each issue ≥ 2.5× fewer `apply_matrix` calls at 20 qubits (qsim's greedy fuser achieves ~3–5× there) |
| **F-C3** | circuit mode stays ahead of qsim-cusv on all 9 workloads at 20 qubits, and a new n=28–30 circuit-mode comparison (where bandwidth, not overhead, dominates) shows ≤ 1.1× qsim-cusv wall time on qft, qaoa, quantum_volume, random |
| **F-C4** | fusion is transparent: on by default, `fusion_max_qubits=0` restores today's one-op-one-call behavior bit-for-bit, and the choice is reachable from the benchmark backend (`cirq-bluesv`) without editing the suite |

## 3. Design

### 3.1 Where fusion runs

Entirely inside `CirqRunner.compile()`, between the existing lowering loop and
`self.ops`. The lowered per-op records `(matrix, targets, controls, values)`
are already exactly a gate IR; fusion is a pass over that list producing a
shorter list of the same shape. `apply_all()` and everything downstream
(matrix cache, launch path, sampler) need **zero changes** — fused matrices
≤ 64 KiB ride the M3 content-addressed matrix cache for free (a C64 k=4 fused
matrix is 2 KiB, k=5 is 8 KiB).

The benchmark times `run()`, not `preprocess_circuit()`, so fusion's host cost
lands outside the measured region — but keep it O(ops · 2^2k) with small
constants anyway (see §3.5); it must not become the new 83 µs story.

### 3.2 Fusion cap: k ≤ 4 by default, measured not assumed

The cap is a bluesv-specific decision and our own sweep already made it:

| k | single GB/s (n=30, low targets) | verdict |
|---|---|---|
| 1–4 | 1501–1616 (78–84 %) | flat — fuse freely |
| 5 | 795 (41 %) | ~2× slower per pass; fusing two k=4 passes into one k=5 pass is a wash on bandwidth and only wins on call overhead |
| 6 | 261 (13 %) | never fuse into this |

Default `fusion_max_qubits=4` in both precisions (C128 k=5 is 0.51x of the
real library — the known M3 leftover — so 4 is right there too). Make it a
constructor argument plus `BLUESV_FUSION` env override so the k=5 tradeoff can
be re-measured per machine, and revisited if the C128 k=5 kernel gap ever
closes.

### 3.3 Build vs reuse — considered and settled

Before writing a fuser, both plausible reuse routes were checked on this
machine's installed versions (qsimcirq 0.15.0, cirq 1.4.1). Neither survives.

**qsimcirq's own fuser is not callable from Python.** The fusion code
(`BasicGateFuser`, `MultiQubitGateFuser`) is C++ template code compiled into
the pybind `.so`; the extension's entire surface is gate constructors plus
`qsim_simulate*` / `qsim_sample*`, each of which does
translate → fuse → simulate atomically inside C++. There is no entry point
that takes a circuit and returns a fused one. Reuse would mean a new pybind
wrapper over qsim's headers plus converters between qsim's internal gate
structs and our lowered records — a C++ build dependency in a currently pure
Python/CuPy project, for an algorithm that is ~60 lines in §3.4.

**cirq's `merge_k_qubit_unitaries` is callable but structurally capped at
2-qubit fusion.** Measured, `k` = requested cap:

| circuit | ops | k=2 | k=3 | k=4 | largest fused gate |
|---|---|---|---|---|---|
| qft, 10 qubits | 55 | 45 | 45 | 45 | 2q |
| dense random, 10 qubits | 176 | 72 | 72 | 72 | 2q |

k=3 and k=4 output is identical to k=2. The cause is in the source: the
underlying `cirq.merge_operations` only merges an op pair when one's qubit
set is a **subset** of the other's — it absorbs a 1q gate into an adjacent 2q
gate but can never take gates on (0,1) and (1,2) and grow a 3-qubit block. So
it delivers 2.4× on dense random circuits but only 1.2× on qft (whose CZs
pairwise share just one qubit), and can never reach the k≤4 dense blocks the
§1 bandwidth argument — and F-C2's ≥ 2.5× target — depend on. qsim itself is
the evidence this cap matters: `MultiQubitGateFuser` exists precisely because
the subset-only basic fuser left performance on the table.

**Verdict: port the algorithm, not the code.** §3.4 is essentially qsim's
greedy fuser generalized to our lowered records — nothing novel is being
invented. Where reuse does earn its keep is *testing*:
`cirq.merge_k_qubit_unitaries(k=2)` is a verified-correct independent fuser,
so it serves as a differential oracle in §4.

### 3.4 The clustering algorithm — greedy, order-preserving, no commutation

Same family as qsim's greedy fuser: a single forward walk, no gate reordering,
no commutation analysis. Correctness then needs only one invariant: **the
relative order of any two ops sharing a qubit is preserved**, which the
algorithm below guarantees structurally.

Maintain `last_cluster[q]` — the open cluster that most recently touched qubit
`q`. For each lowered op with qubit set `Q` (targets ∪ controls, see §3.6):

1. Let `C = {last_cluster[q] for q in Q, if set}`.
2. If all of `C` is a single cluster `c` (or `C` is empty and some open
   cluster exists whose qubit set already contains `Q` — the cheap
   subset case) and `|qubits(c) ∪ Q| ≤ fusion_max_qubits`: **absorb** the op
   into `c` and update `last_cluster` for `Q`.
3. Otherwise **close** every cluster in `C` (they must execute before this
   op) and open a new cluster containing the op.

Closing a cluster emits one fused `(matrix, targets, (), ())` record at the
position of its *last* member, which keeps the emitted list a legal
topological order of the original circuit. Single-qubit runs, the
1q-into-2q absorption that dominates qft/quantum_volume/random, and diamond
patterns all fall out of the same three rules — no special cases.

Deliberate non-goals (each is a possible later pass, none blocks F-C1–F-C4):
no commutation-aware reordering (e.g. sliding a Z past a control), no
diagonal-gate fusion into `apply_generalized_permutation_matrix`, no
cross-cluster CSE beyond what the M3 matrix cache already gives us.

Rules 2 and 3 above are as-implemented only up to F0 — measuring them found the
close-all in rule 3 to be the dominant loss, and **§3.4b replaces it**.

### 3.4b Cluster merging — added in F0.5

§3.4 as written above does not reach F-C2. Measured at cap 4, 20 qubits, on the
suite's own circuits, before any merging:

| workload | raw ops | fused | ratio | F-C2 |
|---|---|---|---|---|
| qft | 220 | 105 | 2.10× | ≥ 2.5× |
| qaoa (p=1) | 610 | ~570 | 1.07× | ≥ 2.5× |

Instrumenting *why* each op failed to absorb — `absorb` = fused, `multi` = `C`
held more than one open cluster, `cap` = the union overflowed the cap, `fresh` =
`C` empty — is unambiguous: qaoa cap 4 is `absorb 4, multi 19, cap 0, fresh 37`
and qft cap 4 is `absorb 115, multi 41, cap 14, fresh 50`. **Zero cap
overflows on qaoa**: the budget was never the constraint, rule 3 was. The
mechanism is a leading `H` layer, which opens one 1-qubit cluster *per qubit*, so
every subsequent 2-qubit gate sees two open clusters and rule 3 closes both
instead of putting them together — exactly the shape qaoa, qpe and qft's ladders
all start with.

**The invariant that licenses merging.** `last_cluster` is maintained as an
*ownership* map: for every open cluster `c` and every `q ∈ qubits(c)`,
`last_cluster[q] is c` (closing a cluster deletes all of its qubits). Open
clusters are therefore pairwise qubit-disjoint, so (a) members of two different
open clusters pairwise commute, and (b) anything already *emitted* between them
shares no qubit with either — had a closed cluster shared a qubit with a
still-open one, the op in question would have absorbed into it or closed it. Two
open clusters may thus be concatenated and emitted together at the current op's
position and the result is still a legal topological order. `plan_clusters`
checks the invariant by size on every step (`Σ|qubits(c)| == len(last_cluster)`,
O(#open) per op); the full `last_cluster[q] is c` sweep is a test.

**Rule 3 becomes, for an op with qubit set `Q` and `C` = the open clusters
owning any of `Q`:**

1. `|Q| > cap` → close all of `C`, emit the op standalone (§3.6, unchanged).
2. `|⋃qubits(C) ∪ Q| ≤ cap` → **merge** all of `C` into one cluster (members
   ordered by input index) and absorb the op. `|C| = 1` degenerates to §3.4's
   plain absorb.
3. otherwise **partial merge**: keep as much of `C` as fits the
   `cap − |Q|` budget, close the rest — every cluster of `C` must either join the
   op's cluster or be emitted before it.

Because open clusters are disjoint, keeping `c` costs exactly `|qubits(c) − Q|`
new qubits and the costs add, so case 3 is a tiny knapsack resolved greedily; 2
and 3 are one code path. Ties break on `members[0]`, so no set iteration order
leaks into the output. The "cheap subset case" of §3.4 rule 2 is *removed*: the
ownership invariant makes it unreachable (if an open cluster contains `q ∈ Q`
then `last_cluster[q]` is that cluster, so `C` is not empty).

**Keep-heuristic: cheapest-first** — keep the clusters that add the fewest new
qubits, i.e. keep as *many* as fit, since every cluster not kept is one more
emitted record. Five deterministic orders measured at cap 4, fused op counts
(`cheapest` = `+|qubits(c) − Q|`, `widest` = `−|qubits(c) − Q|`, `most_members` =
`−len(members)`, `value_ratio` = `−len(members)/max(|qubits(c) − Q|, 0.5)`,
`oldest` = `+members[0]`; a sixth, newest-first, was never better than the best
of these on any workload):

| workload | raw | cheapest | widest | most_members | value_ratio | oldest |
|---|---|---|---|---|---|---|
| qft | 220 | 91 | 90 | 90 | 90 | 90 |
| iqft | 220 | 82 | 77 | 77 | 77 | 77 |
| qaoa | 610 | **79** | 95 | 95 | 84 | 95 |
| qpe | 238 | 79 | 79 | 79 | 77 | 77 |
| quantum_volume | 300 | **107** | 108 | 108 | 108 | 108 |
| random | 267 | 56 | 57 | 57 | **55** | **55** |
| simon | 37 | **9** | 11 | 9 | 11 | 11 |
| ghz / hidden_shift | 20 / 90 | 7 / 10 | 7 / 10 | 7 / 10 | 7 / 10 | 7 / 10 |
| **total** | 2002 | **520** | 534 | 517 | 530 | 537 |

`most_members` wins the total by 3 records (517) while losing qaoa — the largest
circuit — by 5, so op count alone does not decide it. **Cheapest-first stays**:
the totals are inside the noise of a greedy heuristic, and it wins the two
biggest and densest workloads (qaoa by 16, quantum_volume) plus simon. F2
measures wall time, which is the criterion that actually matters (a record is not
a fixed cost — a 4-qubit fused pass is not the same price as a 2-qubit one), and
that is where this gets arbitrated; revisit only with F2 numbers in hand.

**Result** (cap 4, n=20, the F-C2 proxy):

| workload | raw ops | F0 | F0.5 | ratio | ≥ 2.5× |
|---|---|---|---|---|---|
| qft | 220 | 105 | 91 | 2.42× | **no, 3 % short** |
| iqft | 220 | — | 82 | 2.68× | yes |
| qaoa (p=1) | 610 | ~570 | 79 | 7.72× | yes |
| quantum_volume | 300 | — | 107 | 2.80× | yes |
| random | 267 | — | 56 | 4.77× | yes |
| ghz / hidden_shift / qpe / simon | 20 / 90 / 238 / 37 | — | 7 / 10 / 79 / 9 | 2.86× / 9.00× / 3.01× / 4.11× | — |

Merging is the whole story on qaoa (1.07× → 7.72×). Host cost rose from 4–7 µs
to 22–27 µs per raw op — real work, since clusters now actually reach k=4 — which
is 13 ms for the 610-op qaoa compile, still inside the §6 estimate and still
outside the timed `run()` region.

**qft's 2.42× is left open for F2, deliberately.** Every one of the six
heuristics lands at 90–91 records, so keep-order is not the lever, and F-C2 is a
proxy for F-C3 (wall time), which is the real gate. Not chased now; if F2 shows
a wall-time gap on qft the two candidate fixes are already known and belong to
F3: cap 5 in single precision (qft → 54 records, 4.07×, and C64 k=5 is
1.07–1.10× of the real library) or commutation-aware absorption, which is
exactly what qft's CZ ladder wants — the same mechanism as the `CZ(0,1);
CZ(1,2); H(0)` witness in §4.3. Do not weaken F-C2 to match the measurement.

### 3.4c Commutation-aware absorption — added in F3

F2 measured the wall-time gap §3.4b predicted, and it is qft and only qft: 1.18×
of qsim-cusv at n=30 (`docs/RESULTS_benchmarks_gpu.md`, "Fusion verdict"), on 2.27× fewer
calls where F-C2 asks for 2.5×. The cause is the one §3.4 named as a deliberate
non-goal. qft's CZ ladder is gates that pairwise share *exactly one* qubit, so
under an order-preserving walk every one of them closes a cluster it could have
lived beside; qsim wins qft because its fuser reorders. **F3 takes the
commutation route, not the cap-5 route** — an adaptive cap is a separate, later,
cheaper lever, and the genperm/diagonal-run route touches the emit path and the
GPU API surface.

**The relation, kept minimal.** Two lowered records may swap iff their qubit sets
are disjoint, **or both records are diagonal** — off-diagonal entries ≤ 1e-12 in
the *target* matrix, an absolute tolerance because entries are unitary-bounded
and Cirq's analytic diagonal gates lower exactly diagonal. Peeled controls
preserve diagonality, so a diagonal record is diagonal on all of
`targets ∪ controls`, and any two diagonal records commute outright (they are
simultaneously diagonal in the computational basis). `CZPowGate`/`rz`/`Z`/`S`/`T`
and controlled versions of them lower diagonal; `H`/`X`/`CNOT`/`SWAP` dense.
Per-qubit block-diagonality (a CNOT *is* diagonal on its control) is deliberately
**not** exploited: the all-or-nothing test is a 4^m scan with m ≤ cap, and it
makes the correctness argument one paragraph instead of a case analysis.

**Ownership becomes coexistence.** Several open clusters may now share a qubit,
provided neither is *dense* on it. Each cluster carries `dense_qubits`, the union
of the qubit sets of its non-diagonal members, and §3.4b's disjointness invariant
is replaced by:

> for any two distinct open clusters `c`, `c'`:
> `c.dense_qubits ∩ c'.qubits = ∅` and `c.qubits ∩ c'.dense_qubits = ∅`.

The bookkeeping is two maps: `touch[q]`, every open cluster containing `q`, and
`owner[q]`, the unique open cluster dense on `q` (`owner[q]` set ⇒
`touch[q] = [owner[q]]`, which is how `plan_clusters` checks the invariant by
size in O(#open + n) per op).

**Rule 3 splits by the op's own diagonality.** For an op with qubit set `Q`,
diagonal flag `d`, and `C` = the open clusters containing any of `Q`:

1. `|Q| > cap` → close all of `C`, emit the op standalone (§3.6, unchanged).
2. `d` false → every cluster of `C` must join the op's cluster or be emitted
   before it: keep as much of `C` as fits, close the rest. This is §3.4b verbatim.
3. `d` true → only the **walls**, `{c ∈ C : c.dense_qubits ∩ Q ≠ ∅}`, must
   merge-or-close; everything else in `C` already commutes with the op. Run the
   same keep-knapsack over all of `C`; walls that are not kept close, and
   **non-walls that are not kept stay open**. That single "stay open" is the
   entire new freedom, and it is what lets a CZ ladder pile phase gates into
   several coexisting clusters instead of a chain of closes.

**Correctness.** Members stay ascending by input index (absorb appends the max,
merging merge-sorts), so composition inside a cluster follows input order and the
emitted sequence — clusters by `emit_at`, members in order — is a permutation of
the input. Take any inverted pair `i < j` sharing a qubit `q` that the
permutation applies the other way round. `j`'s cluster emitted before `i`'s, so
both clusters were open at step `j`, and coexistence then puts `q` in neither
cluster's `dense_qubits` — a dense member touching `q` would have put it there —
so both records are diagonal, so they commute. Disjoint pairs commute trivially.
Bubble-sorting the emitted sequence back to input order therefore only ever swaps
adjacent commuting pairs, and the product is unchanged. §3.4's topological-order
invariant weakens to exactly this, and it is what the tests pin:

> for any two input ops `i < j` sharing a qubit, `i`'s cluster is emitted no later
> than `j`'s, **unless both records are diagonal**.

**Knapsack, generalized.** Candidates may now overlap each other, so keeping `c`
costs `|c.qubits − union_so_far|` rather than the static `|c.qubits − Q|`: pick
the cheapest candidate against the running union, keep it if the union still fits
the cap, repeat. On pairwise-disjoint candidates marginal cost equals static cost
and never moves, so this reproduces §3.4b's one-pass greedy exactly. The
keep-heuristic itself is untouched — cheapest-first, arbitrated on wall time in
F2, and not a variable in this milestone.

**Two bounds.** `_MAX_OPEN = 64` closes the least-recently-touched cluster when
too many stay open at once (an all-diagonal stretch is the only path that never
forces a close, and it is the only superlinear one); ties break on `members[0]`,
as everywhere else, so no set iteration order reaches the output. **Measured
headroom is thinner than it looks**: peak open clusters on the suite's own
circuits are qft 22 at n=20 and **47 at n=30**, qaoa 30, quantum_volume 15 —
i.e. qft grows with `n` and would start evicting somewhere past 40 qubits.
Eviction costs fusion quality, never correctness, and 64 is kept as designed
rather than tuned on one workload — but it is the first thing to check if a run
wider than n=30 fuses worse than this section predicts. And
`commute=False` / `BLUESV_COMMUTE=0` forces every record dense, which makes
`walls = C`, every `touch[q]` a singleton and the knapsack a choice among
disjoint candidates — i.e. it degenerates to the F2 walk, ownership invariant and
all, which is both the escape hatch and the controlled A/B.

**Result** (cap 4, record counts on the suite's *own* cached circuits, replayed
through `fuse` with `commute` off then on — so this is a controlled A/B, not two
runs):

| workload | raw | F2 | F3 | ratio |
|---|---|---|---|---|
| **qft** n=20 | 220 | 91 | **55** | 2.42× → **4.00×** |
| **qft** n=30 | 480 | 211 | **120** | 2.27× → **4.00×** |
| **iqft** n=20 | 220 | 82 | **56** | 2.68× → **3.93×** |
| **qpe** n=20 | 238 | 79 | **56** | 3.01× → **4.25×** |
| random n=20 | 264 | 55 | 54 | 4.80× → 4.89× |
| qaoa n=20 / n=30 | 610 / 1365 | 79 / 170 | 79 / 170 | unchanged |
| quantum_volume n=20 / n=30 | 300 / 450 | 107 / 161 | 107 / 161 | unchanged |
| ghz / simon / hidden_shift n=20 | 20 / 37 / 90 | 7 / 9 / 10 | 7 / 9 / 10 | unchanged |
| **total** n=20 | 1999 | 519 | **433** | |

The `commute=False` column reproduces every F2 number exactly, which is the
degeneracy claim above measured rather than argued. **F-C2 is met on every
workload**, and the §3.4b non-monotonicity risk did not materialize: nothing
regressed, four workloads improved, five are byte-identical. qft reaches at cap 4
what F2 could only reach at cap 5 (119 records) — without cap 5's measured 1.40×
per-pass penalty, which is why the adaptive cap is now unnecessary rather than
merely deferred. Wall time is F3's actual gate; see `docs/RESULTS_benchmarks_gpu.md`.

### 3.5 Composing the fused matrix — one convention, one helper

All composition happens in the bluesv convention the lowered records already
use: `targets[0]` = least significant matrix index bit. For a cluster over
sorted qubit list `T` (|T| = k), start from the identity tensor of shape
`(2,)*2k` and for each member op contract its `(2,)*2m` unitary onto the axes
matching its qubits' positions in `T` via `np.tensordot` + `transpose` —
never `np.kron` (kron would re-raise the endianness trap the module docstring
warns about, and the tensordot form is what `bluesv/ref` already does for its
NumPy model, so there is prior art in-tree to crib from and test against).

Cost per absorbed op: one contraction of a 2^2m matrix into a 2^2k tensor,
k ≤ 4 → sub-microsecond in NumPy. Compose in complex128 regardless of run
precision and cast once at emit, so a long 1q chain doesn't accumulate C64
rounding before it ever reaches the GPU.

### 3.6 Controlled operations

Today controls are peeled so the GPU touches half (quarter, …) the volume.
Fusion changes the calculus: a CNOT absorbed into a k≤4 dense cluster saves a
whole SV pass, which beats the halved-volume pass it came from.

Rule: a controlled op **joins clustering as a dense unitary over
targets ∪ controls** (i.e. `cirq.unitary(op)` of the whole controlled op,
qubit-reversed as usual) whenever that fits the cap — this is what qsim does
and is what makes ghz (a CNOT chain) and qaoa (ZZ layers) fuse at all. Only
when `|targets ∪ controls| > fusion_max_qubits` does the op stay standalone
and keep today's peeled control path (`controls`/`values` populated), where
the halved touched volume is still the right call. `_control_values`'s
`None` fallback (SumOfProducts etc.) already produces a dense unitary and
needs no new handling.

### 3.7 Surface changes

* `CirqRunner(nqubits, precision, fusion_max_qubits=4)`; `0`/`None` disables.
* `bluesv/integration/backend_bluesv.py`: read `BLUESV_FUSION` (default 4) so
  the installed benchmark backend is controllable without touching the suite,
  per the zero-edits rule that C2/C3 were built on.
* `compile()` keeps returning `self.ops` — now the *fused* list — so the C3
  table's `ops` column automatically reports fused call counts; note this in
  `docs/RESULTS_benchmarks_gpu.md` when re-measuring.

## 4. Testing (extends the existing endianness-pinning strategy)

1. **Unit tests for composition** (`test_cirqsim.py`): fused matrix of a
   hand-picked cluster (1q chain; 1q+CNOT; two overlapping 2q gates) equals
   `cirq.Circuit(...).unitary(qubit_order=...)` with the qubit-reversal
   applied — pins the §3.5 convention independently of the GPU.
2. **Clustering invariants**, no GPU: for randomized circuits, (a) emitted
   list is a topological order of the input restricted to shared-qubit pairs,
   (b) no cluster exceeds the cap, (c) `fusion_max_qubits=0` reproduces
   today's lowering exactly (list equality).
3. **Differential oracle** (§3.3), no GPU: for randomized ≤ 10-qubit
   circuits, our fuser at cap 2 and `cirq.merge_k_qubit_unitaries(k=2)` — an
   independent, verified fuser — must both preserve the circuit unitary
   (`cirq.allclose_up_to_global_phase` against the unfused original).

   This test also predicted that our cap-2 op count would be ≤ cirq's, since
   §3.4 subsumes subset-merging. **Measured false** (F0): cirq wins 75/75
   sampled random 1q/2q circuits at cap 2 and 19/160 even at cap 4, because
   `cirq.merge_operations` slides an op *backwards* past disjoint-qubit ops and
   §3.4's emit-at-last-member rule cannot. Minimal witness — `CZ(0,1); CZ(1,2);
   H(0)`: cirq 2 ops, ours 3, still 3 after F0.5's merging (at cap 2 the budget
   is saturated, so merging cannot help). What is pinned instead is the direction
   that holds — both fusers preserve the unitary, neither emits more than the raw
   lowering — plus the witness itself, so that an F3 commutation pass shows up as
   a failing test rather than as nothing.
4. **End-to-end**: every existing `test_cirqsim.py` state-vector comparison
   against `cirq.Simulator` runs with fusion on 4 *and* off, both precisions'
   tolerances, plus new 10-qubit randomized circuits mixing 1q/2q/3q gates,
   controlled `MatrixGate`s, and a control count that forces the §3.6
   standalone path. Sampler bit-order tests rerun with fusion on.
5. **Benchmark gate**: `simon` post-processing (the suite's only implicit
   correctness gate) plus the direct `y · s ≡ 0 (mod 2)` check from
   `docs/RESULTS_benchmarks_gpu.md` §C3, with fusion on.

## 5. Milestones

* **F0 — composition + clustering, host-only.** The fusion pass as a pure
  function `fuse(ops, nqubits, max_qubits) -> ops`, tests 1–3 green
  (including the cirq differential oracle). No behavior change anywhere (not
  yet wired in).
* **F0.5 — cluster merging** (§3.4b), host-only. Rule 3 replaced by
  merge/partial-merge, the ownership invariant pinned by a test, the randomized
  grids extended with the qaoa shape that motivated it. F-C2's proxy met on
  every workload except qft (2.42×, left open for F2).
* **F1 — wire into `compile()`,** constructor/env plumbing, tests 4–5 green,
  full suite green. Fusion on by default from here.
* **F2 — measure and tune.** Re-run `baselines/compare_circuit.py 20` (F-C2,
  F-C3 first half); add an n=28 or n=30 circuit-mode comparison against
  qsim-cusv for the four dense workloads (F-C3 second half); sweep
  `BLUESV_FUSION` ∈ {2,3,4,5} once to confirm 4 is the knee on this A100.
  Update the C3 section of `docs/RESULTS_benchmarks_gpu.md` with fused numbers and the
  op-count deltas.
* **F3 (stretch, only if F2 leaves a gap)** — diagonal-run fusion via the
  genperm path, or commutation-aware absorption of Z-likes through controls.

## 6. Risks / open questions

* **Cluster-shape sensitivity.** Fused targets are arbitrary (possibly high)
  bit positions; the api sweep shows high targets are fine at k ≤ 4
  (`25..29` row aside, that's k=5), but F2 should confirm on real fused
  circuits, not just the benchmark's `0..N-1` placement.
* **Matrix-cache dilution.** Fused matrices are more distinct than raw gates
  (angles baked in), so the M3 ≤ 64 KiB content cache hits less often. At
  most this re-exposes the ~24 µs `_prepare_matrix` upload per *distinct*
  fused gate — bounded by call count, which fusion itself is shrinking; watch
  `cpu_time` in F2 for regressions.
* **`compile()` cost on huge circuits — Python vs C++ is a non-issue here,
  measured.** Fusing in Python instead of qsim's C++ costs a one-time
  compile constant: composing 610 ops (qaoa scale) into k=4 complex128
  clusters via tensordot measures **~18 µs/op ≈ 11 ms per compile**, plus
  ~0.5 ms of clustering bookkeeping. That sits outside the timed `run()`
  region, is amortized over the suite's 13 replays per compile (qsim
  re-fuses *every* simulate call and relies on C++ to make that free; we
  fuse once and replay), and is repaid by a single eliminated SV pass at
  n=30 (~21 ms). The real exposure is many *distinct* circuits compiled
  once each (e.g. a parameter sweep); if F2 ever shows compile time in the
  suite's `cpu_time`, memoize composition per (member-matrix-ids,
  positions) tuple — do not optimize before that.
