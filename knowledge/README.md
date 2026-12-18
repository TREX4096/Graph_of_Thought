# knowledge/ — index and authority order

Generated 2026-11-23 by a Claude Chat session, reconstructing project history
from the conversation record (2026-09-14 → 2026-11-23) plus inspection of the
repository and the GPU server.

> **⚠️ Do not commit this directory.** `HANDOFF_20261120.md` states:
> *"Never commit `PLAN.md` …, `knowledge/`, `report/`."*

---

## Authority order — read in this order, believe in this order

| Rank | Source | Why |
|---|---|---|
| 1 | **`CoarseGoT.pdf`** (repo root, untracked) | The method itself. The guide's handbook. Defines `Contract`, the scorer, E0–E8. |
| 2 | **`HANDOFF_20261120.md`** (this folder) | Written 2026-11-20 with direct server access. **More accurate than anything I reconstructed.** |
| 3 | **`PLAN.md`** (repo root, uncommitted, 815 lines) | Operating plan for HPC work, written for the next instance. |
| 4 | The eight files below | Historical reconstruction. Good for *why* decisions were made; defer to 1–3 on current state. |
| 5 | `explanation.md`, `README.md`, the deck | Contain superseded numbers. See corrections. |

---

## The files

| File | Contents |
|---|---|
| `PROJECT_OVERVIEW.md` | identity, objectives, phase status, headline results, November work |
| `TECHNICAL_ARCHITECTURE.md` | package layout, the two graphs, operation vocabulary, backends, data, scoring, metrics, server ops |
| `DECISION_LOG.md` | 21 decisions, chronological, with reasoning and trade-offs |
| `RESEARCH_AND_REFERENCES.md` | every paper/repo/dataset, what it influenced, ✅verified vs ⚠️needs-recovery |
| `IMPLEMENTATION_HISTORY.md` | build log by commit, plus "small details that matter later" |
| `EXPERIMENTS_AND_FAILURES.md` | 9 bugs, 6 reasoning errors, 4 tooling failures, all experiment results |
| `OPEN_ISSUES.md` | 12 open issues by severity |
| `NEXT_STEPS.md` | reconciled with `CoarseGoT.pdf` §24 execution order |
| `PROJECT_CLAUDE.md` | how the user works; standing corrections; what not to do |

---

## Corrections to my own reconstruction

Found after `HANDOFF_20261120.md` was read. The files have been patched, but a
reader who skimmed an earlier version should know:

| # | I wrote | Correct |
|---|---|---|
| 1 | "GoT compression never attempted" | **Wrong.** `CoarseGoT.pdf` fully specifies it; E8A has run. `Contract` is still unbuilt, which is the accurate statement. |
| 2 | Naive compression: 9× cheaper → error 10.50 vs IO 9.83 | **WITHDRAWN** — mixed mock and real numbers. Still wrong in the deck and `explanation.md`. |
| 3 | Step-entropy results quoted as findings | **All pre-2026-11-19 R1 entropy results are INVALID** — the R1 template pre-opens `<think>`, so the recap and "Final answer" were treated as steps and pruning could leak the answer. Fixed in `c5fa073`. |
| 4 | "No significance test anywhere" | **Wrong.** Hard-MATH-500 forced-answer ablation: low@0.8 22 vs high@0.8 39, **McNemar p = 0.0009** → entropy criterion **not supported**. |
| 5 | "60 tests pass" | **121 passed + 1 strict xfail** (a known scorer comma bug: `"12"` matches `"1,2"`). |
| 6 | Branch `main` | Work is on **`entropy-protocol-fixes`**. |
| 7 | Conda env `/home/subhanu/Time_series_Diffusion` | **`/DATA/subhanu/environments/GOTComp-cu121`** and **`/DATA/subhanu/environments/gptoss-vllm011`**. Both have an `activate.d` hook fixing tmux `LD_LIBRARY_PATH` — **always `conda activate`, never bare python, inside tmux**. |
| 8 | Server `10.208.67.120` | Two documents say **`10.208.67.23`**; treat that as canonical. |
| 9 | Disk 45 GB free, 98% full | `/home` ~481 GB free, `/DATA` 3.4 TB free (as of 11-20). |

---

## The one-paragraph version

GoT was replicated faithfully; its **structural** claims reproduce exactly
(volume 20 at latency 9, the only scheme that aggregates) and its **quality**
claim does not at 7B (ToT 7.45 @ 2,185 tokens beats GoT 8.28 @ 7,910). About
65% of GoT's tokens go to aggregation. Step entropy was tested as a cheap
criterion for which vertices to drop and, after a protocol fix, **failed a
properly controlled test** (McNemar p = 0.0009). The project's own method —
**CoarseGoT**, adding a `Contract(Ti,Tj)` operation driven by a learned pairwise
risk scorer over a frozen LLM — is fully specified in `CoarseGoT.pdf` but
**`Contract` is not yet implemented**; only E8A (reasoning-effort sweep, where
gpt-oss-20b **medium beats high**: 94% vs 90% on 4× fewer tokens) and a
best-of-n cost study (**Think@n** matches Cons@n accuracy at half the cost) have
run. Next step per the handbook: **E0 graph-logging sanity check**, then
implement `Contract`.
