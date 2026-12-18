# NEXT_STEPS

> As of 2026-11-23, HEAD `02f77ca`.
>
> **Authority:** `CoarseGoT.pdf` §24 is the project's own execution order and
> supersedes anything here it contradicts. `PLAN.md` (815 lines, rewritten
> 2026-11-19) is the operating plan for HPC work. This file reconciles both with
> what is actually on disk.

---

## Step 0 — Orientation (do this first, ~20 minutes)

A new instance should not write code before doing these.

1. **Read `CoarseGoT.pdf`.** 20 pages. It is the defining document and it is
   *not committed*. §1 (what the method is), §2 (worked example), §4
   (supervision mathematics), §6 (required code changes), §9 (experiment
   roadmap), §24 (execution order).
2. **Read the rewritten `PLAN.md`** — operating plan, HPC commands, conventions.
3. **`git show c5fa073`** — the Nov-19 protocol fix. It supersedes parts of the
   entropy work these knowledge files describe (`OPEN_ISSUES.md` #4).
4. **Commit the untracked work** (`OPEN_ISSUES.md` #6) — `CoarseGoT.pdf`, the
   `bon_*` scripts, `report/`, `PLAN.md`. Losing `CoarseGoT.pdf` would be bad.
5. **Confirm the server address** — 10.208.67.120 vs 10.208.67.23 (#10).
6. **Check whether the credentials were rotated** (#1). If not, say so again.

---

## Step 1 🔴 — E0: graph logging sanity check

**Why first:** the handbook is explicit — *"Ensure topology is real before any
coarsening analysis."* Everything downstream reads the logged graph; if the
topology is wrong, every label is wrong.

Required checks (`CoarseGoT.pdf` §10), model R1-7B:
- depth is not a default zero
- parent lists are populated
- aggregation nodes can have multiple parents
- **discarded branches are retained in the saved fine graph** ← our `KeepBest`
  currently returns copies and prunes; verify discarded thoughts still persist
- every node records operation type and token usage
- graph reconstruction from JSON reproduces all edges

Fill E0's table (Train/Dev/Test × Problems/Nodes/Edges/Multi-parent/Invalid).

**Code likely needed** (§6.1, §6.2): extend the node schema and log every graph
checkpoint. `got/controller.py` already exposes `all_thoughts()` and
`graph_summary()`; there is **no checkpoint serialisation**, so this is new work.

---

## Step 2 🔴 — Implement `Contract(Ti, Tj)`

**No `Contract` operation exists in `got/operations.py`.** This is the single
missing piece that makes the project its own contribution rather than a
replication.

Semantics (§1.2, §2):
- considered **only for structurally compatible alternative states**
- `GoT Aggregate` = combine complementary information;
  `CoarseGoT Contract` = **remove a redundant distinction**
- no new LLM call — this is pure graph surgery
- maintain an integer `cluster_id[u]` vector, **not** a dense `C` matrix
  (§2.1 is explicit: dense `C` is for the write-up, not the implementation)
- adjacency update `A' = Mᵀ A M`
- newly generated thoughts always start as **singletons** (§2, Eq. 6)
- if no pair passes, `M = I` and behaviour is **exactly** GoT

Plus acceptance tests, and the C1/C2 constraints already specified in
`PROJECT_OVERVIEW.md` §2.

> **Cheapest first move, still valid from 2026-09:** *level contraction* —
> replace the two pairwise merge levels with a single 4-way `Aggregate`.
> Provably satisfies C1 and C2, removes a level, and is implementable with the
> existing `Aggregate` class. It is a **structural** contraction needing no
> learned scorer, so it tests the plumbing before the scorer exists.

---

## Step 3 🟠 — Paired-risk label generation (R1-7B)

`r_ij(G_t) = J_π(G_t^{i∼j}) − J_π(G_t)` — run the *same remaining GoT program*
twice, once with the pair contracted, once without, and difference the loss.

Critical detail (§4, Eq. 10): **use the same seeds ω_k in both continuations.**
Paired seeds are what makes the estimate usable under stochastic decoding.

Handbook order: generate a 50–100 problem smoke label set and **inspect examples
manually** before training anything.

---

## Step 4 🟠 — Train the scorer, run E1/E2

Train `f_φ` on features available at the checkpoint (§4.2):
`[e_i, e_j, |e_i−e_j|, e_i⊙e_j, cos(e_i,e_j), H_i, H_j, d_i, d_j, same-parent,
operation types, …]`

**Acceptance bar from the handbook: the MLP must beat cosine and entropy
baselines.** This is where the entropy work earns its keep — as a *baseline to
beat*, not as the mechanism. Our chain experiments suggest entropy will be weak
on short dense vertices (`OPEN_ISSUES.md` #8), which makes it a fair bar.

E1 = controlled contraction sweep (the 0–90% fixed ratios, **diagnostic only**).
E2 = can the learned scorer predict measured contraction harm?

Do not proceed to E3–E7 until E1/E2 pass (§9, explicit).

---

## Step 5 🟡 — Finish R2–R5 of the GoT matrix

`bash scripts/run_tmux.sh` — already scripted. R4 (aggregation-attempt sweep) and
R5 (chunk-count sweep) directly inform contraction policy. Cheap; just never rerun.

---

## Step 6 🟡 — Reporting discipline

`CoarseGoT.pdf` §20 requires:
- **always separate quality from resource use** (never a single blended score)
- **problem-level uncertainty** — currently absent everywhere
  (`OPEN_ISSUES.md` #9); single runs at temperature 1.0 with n=100 and a +1.0
  margin are not a result yet
- the required plots listed in §20.3

Add seeds and error bars before any number goes into the ICML write-up.

---

## Step 7 🟡 — Housekeeping

- Regenerate the deck (`node docs/make_deck.js …`) — currently shows superseded
  numbers and nothing about E8A, BoN or CoarseGoT.
- Reconcile `BTP_Final_Presentation.pdf` / `endterm_report_final.pdf` /
  `report/main.tex` with the pptx; decide which is canonical.
- Open it once in PowerPoint — the deck has **never been visually inspected**.
- Confirm whether **Think@n** is ours or the cited paper's before claiming it.

---

## What is explicitly *not* next

- **Do not jump to graph-level entropy pruning.** `PLAN.md` says this directly:
  *"Do not jump to graph-level entropy pruning before the chain-level experiment
  is understood and reproduced."* And the evidence now suggests entropy is the
  wrong criterion for short dense vertices anyway.
- **Do not run E3–E7** before E1/E2 pass (§9).
- **Do not force a compression ratio at inference.** §3 is emphatic: κ_q is an
  *output*, not a setting. For a 4–5 state graph the expected behaviour is
  κ_q = 0. The 0–90% sweep is a diagnostic only.

---

## The success criterion

Two versions are on record. Both still stand:

**Operational (2026-09-25, measured):** reach error **7.45 at 2,185 tokens** —
the operating point ToT occupies on sorting-64. GoT is at 8.28 / 7,910.

**Method-level (`CoarseGoT.pdf` §26):** see the handbook's "What a successful
final result would look like" — not transcribed here; read it directly.
