# Decision log (ADRs)

Architecture Decision Records — the chronological log of reasoning for
bluesv. Convention: [Michael Nygard / adr.github.io](https://adr.github.io/).

- Files are numbered monotonically (`NNNN-slug.md`); the number never changes and
  is never reused, so `ls` and this list are always in the order decisions were made.
- Each record has a **Status** and a **Follows / Superseded by** link — that chain
  is the "which comes after which".
- Read top→bottom for the story; within a file, the `## Changelog` runs oldest→newest.
- Each record uses Nygard's template: **Context → Decision → Consequences**.
- An accepted record is not rewritten. A change of mind is a new record that
  `Supersedes` the old one, and the old one's Status flips to `Superseded by NNNN`.

## Before the log existed

The log was started on 2026-09-10. Records 0001–0003 are the three `PLAN_*.md`
files that lived at the repo root and under `docs/` until then, moved here
verbatim with a header block added, and dated by when they were written. The
rest of the pre-log reasoning lives where it was made: the `RESULTS_*.md` files
under `docs/` and per-task working plans that are not part of this repository
(the records cite one of them as "the native-kernels plan"). From here on, any
decision that would be costly to reverse gets its own numbered record.

## Log

| # | Date | Title | Status |
|---|------|-------|--------|
| [0001](0001-custatevec-from-scratch.md) | 2026-08-11 | Recreate cuStateVec from scratch ("bluesv") — founding plan, milestones M0–M4 | Accepted — M0–M4 done — followed by 0002, 0003 |
| [0002](0002-cirq-gate-fusion.md) | 2026-08-11 | Automatic gate fusion in `bluesv.cirqsim.CirqRunner` (F0–F1, F0.5, F3) | Accepted — all stages landed; qft 1.18x → 0.71x of qsim-cusv; last amended 2026-08-19 — follows 0001 — followed by 0003 |
| [0003](0003-cpu-numba-avx.md) | 2026-09-01 | A real CPU engine for bluesv — Numba JIT + AVX | Superseded by 0004 (2026-09-11) — was Accepted 2026-09-01: CPU1–CPU4 landed, ~2.8x slower than qsim-cpu; displaced by the C++ engine (2026-09-04) — follows 0001, 0002 |
| [0004](0004-remove-numba-cpu-kernels.md) | 2026-09-10 | Remove the Numba CPU kernels; the C++ AVX-512 extension is the only CPU statevector engine | Accepted 2026-09-11 — Numba engine removed; supersedes 0003 and the fallback clauses of the native-kernels plan §3, §8 — follows 0003 |
| [0005](0005-cpu-avx2-second-build.md) | 2026-09-14 | AVX2 for the CPU engine: a second build chosen at import, not a replacement for AVX-512 | Proposed — the fused production path is FMA-bound, not bandwidth-bound, at every size (AVX2 1.5–2.1x slower end to end on Xeon 8573C); AVX-512 stays preferred, AVX2 instance added for Zen 2/3 — follows 0004 |

## Adding a record

1. Copy the template (Context / Decision / Consequences) from any existing record.
2. Name it `NNNN-short-slug.md` with the next number.
3. Set `Date`, `Status` (Proposed / Accepted / Superseded by NNNN / Deprecated),
   and a `Follows:` link to the record it continues (or to the plan
   it continues, for the first records).
4. If it replaces an earlier decision, set this one's `Supersedes` link **and**
   flip the older record's status to `Superseded by NNNN`. If the older decision
   lives in a plan rather than a record, add a dated status line at
   the top of that file pointing here.
5. Append a row to the **Log** table above, and cite the number in commit
   messages as `(ADR 0004)`.
