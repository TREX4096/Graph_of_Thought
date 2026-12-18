# DECISION_LOG

> Chronological. Each entry: problem → options → choice → reasoning → trade-offs
> → consequences → validity.
>
> **Source tags:** `[commit]` = traceable to a git commit; `[chat]` = from the
> Claude Chat history on that date; `[pre]` = predates the recorded chat history
> and is inferred from code comments in the repo — treat as unverified intent.

---

## D-01 · Reading order of the four papers · ~2026-09-14 `[pre]`

**Problem:** four PDFs; which order to study.
**Choice:** CoT → ToT → GoT, with Multimodal-CoT as orthogonal.
**Reasoning:** each paper is a direct response to a mathematical limitation of
the previous. Recorded in `INSTRUCTION.md` as the user's own instruction.
**Status:** valid. Drives the structure of `explanation.md` and deck slides 3–6.

---

## D-02 · Mock backend must be fallible, not an oracle · ~2026-09-14 `[pre]`

**Problem:** the dev laptop (3.5 GB WSL RAM, AMD iGPU, no CUDA) cannot run a
useful model, but the control structure still needs testing.
**Options:** (a) no local testing; (b) perfect mock; (c) deliberately fallible mock.
**Choice:** (c). `MockLM` drops, duplicates and misorders elements and
**degrades with input length**, reproducing the paper's motivating failure.
**Reasoning:** a perfect mock validates nothing — best-of-k, scoring and
aggregation all become no-ops.
**Trade-off:** mock numbers are diagnostics, never results.
**Consequence (learned later):** mock output *always parses*, so it structurally
cannot catch parse-failure bugs. This is exactly how Bug 5 survived to the GPU.
**Status:** valid, with that caveat documented.

---

## D-03 · Batch sibling work into one operation · ~2026-09-14 `[pre]`

**Problem:** four chunks each with their own Generate → 4 serial model calls,
each a batch of one; a GPU sits ~90% idle.
**Choice:** one `Generate` over all four chunk thoughts, then
`KeepBestPerGroup(chunk_index)`.
**Reasoning:** identical graph and identical thoughts; 4 serial calls collapse
to 1 batched call of 4 prompts (12 sequences at k=3).
**Consequence:** introduced the `chunk_index` grouping key, whose loss across the
parser caused Bug 4.
**Status:** valid.

---

## D-04 · Refinement as a fresh vertex, not a literal self-loop · ~2026-09-14 `[pre]`

**Problem:** the paper models refinement as `E+ = {(v,v)}` — a self-loop.
**Choice:** materialise the refined result as a **new vertex** whose predecessor
is the original.
**Reasoning:** a literal self-loop makes the graph cyclic, destroying topological
ordering and the volume computation; it also loses the audit trail of what the
thought used to be.
**Trade-off:** a documented deviation from the paper's formalism.
**Status:** valid. Semantically equivalent; bookkeeping differs.

---

## D-05 · Wire `set_intersection` into the benchmark runner · 2026-09-15 `[chat]`

**Problem:** `got/tasks/set_intersection/` was fully implemented but
**unreachable** — `run_benchmark.py` hard-coded `sorting` in its task registry
and `sorting_error_scope` in `run_one`. Half the paper's core results were
unrunnable.
**Options:** (a) ad-hoc script per task; (b) generalise the registry.
**Choice:** (b). Each task now supplies `load_row`, `build`, `error_scope`,
`max_score`. Also added `cot`, `cot_sc`, `tot` builders + an `improve` prompt to
set intersection (it had only `io` and `got`).
**Verified:** all five schemes run on both tasks; sorting byte-identical to
before the refactor.
**Status:** valid.

---

## D-06 · "There is no dataset to download" — **WRONG, superseded** · 2026-09-15 → 2026-09-18 `[chat]`

**Original claim (2026-09-15):** the GoT tasks are synthetic, so there is nothing
to download; `generate_data.py` is faithful to the paper.
**Correction (2026-09-18):** the authors **do** commit the exact CSVs they ran,
under `examples/` in spcl/graph-of-thoughts. Downloaded to `data/official/`.
**Reasoning for the correction:** running the authors' own inputs removes
"different random data" as an explanation for any discrepancy — which matters
because the project later reports a result that contradicts theirs.
**Consequence:** `_pick()` column sniffing so both schemas work.
**Status:** superseded. `generate_data.py` retained for sizes/overlaps the
authors never published.

---

## D-07 · Target a plain GPU server, not SLURM · 2026-09-16 `[chat]`

**Problem:** the user ran `sudo apt install slurm-client` and was refused; `sinfo`,
`module` absent.
**Finding:** there is **no scheduler**. `slurm-client` would provide commands
with no server to talk to.
**Choice:** `run_direct.sh` (setsid + nohup) and later `run_tmux.sh`.
**Key insight recorded:** *nothing in this project requires root* — conda, pip,
model weights and the benchmark all live under directories the user owns.
**Status:** valid. `scripts/slurm/` retained but unused.

---

## D-08 · Qwen2.5-7B-Instruct as the default model · 2026-09-15 `[chat]`

**Options:** Llama-3.1-8B (gated), Qwen2.5-7B (ungated), larger models.
**Choice:** Qwen2.5-7B-Instruct.
**Reasoning:** ungated — Llama requires licence acceptance and an HF token, and a
missing token kills a queued GPU job. Qwen needs nothing.
**Trade-off:** 7B is below the ~10B scale at which chain-of-thought is reliable
(an *emergent* ability per Wei et al.). Absolute numbers are therefore not
comparable to the paper's GPT-3.5 figures.
**Consequence:** reframed the whole replication as *"replicate the claims, not
the digits"* — the claims are relative and testable on any model.
**Status:** valid.

---

## D-09 · Final corrective pass after the last merge · 2026-09-25 `[commit 42d827d]`

**Problem:** the reference `sorting_032.py` runs `Generate(1,10)` + `Score` +
`KeepBestN(1)` after its final aggregate; our graph stopped at `KeepBest`.
**Choice:** add it, as `Improve(attempts=10)` + `Score` + `KeepBest(1)`,
controlled by `--refine-attempts` (0 disables, as an ablation).
**Reasoning:** merging is where errors concentrate; a corrective pass there is
where it pays.
**Measured (mock, 64 elements):** error 5.45 → 3.40 (−38%) for +40% tokens.
**Status:** valid.

---

## D-10 · Make refinement **monotone** — deviate from the reference · 2026-09-25 `[commit 42d827d]`

**Problem:** `Improve` does not pass the incumbent through, so `KeepBest` ranks
only the k candidates and can return something *worse* than its input.
**Options:** (a) match the reference exactly; (b) feed the incumbent into the
same `Score`.
**Choice:** (b) — `sc_r.add_predecessor(level)` alongside `imp`.
**Reasoning:** with an exact scorer the output is then never worse than the
input. The reference's behaviour is precisely the failure visible in our CoT/ToT
baselines, where a blind rewrite roughly doubled the error scope.
**Note:** this is itself a fan-in (Score with two predecessors), expressible only
because the GoO is a graph.
**Status:** valid, deliberate deviation, documented.

---

## D-11 · Give **ToT** the same treatment · 2026-09-25 `[commit baf521b]` ★

**Problem:** `tot_goo` wired `Score` to the `Improve` op only, so ToT could not
reject a worsening refinement and walked downhill at every level.
**Discovery route:** the result ordering put ToT and CoT *below plain IO*. A
scheme doing strictly more work with an exact scorer has no business losing to
the trivial control.
**Choice:** `sc_l.add_predecessor(current)` at every refinement level.
**Reasoning, two parts:** (1) fairness — the defect inflated GoT's margin in our
favour, by ~18 points; (2) fidelity — ToT's *defining* component is a state
evaluator that prunes bad states, so a ToT that cannot reject one is not ToT.
**Consequence:** ToT 9.87 → 7.45, and **the headline result reversed** — ToT now
beats GoT. Also lowered ToT's measured latency 6.0 → ~5.3, because a rejected
rewrite is genuinely not on the answer's path; `compare_to_paper.py` expectation
changed from a constant to a floor.
**Status:** valid. **The single most important methodological decision made.**

---

## D-12 · CoT deliberately gets **no** `KeepBest` · 2026-09-25 `[commit baf521b]`

**Problem:** CoT also scores below IO. Should it get the same fix?
**Choice:** **No.**
**Reasoning:** a chain has no selection mechanism by definition — that is exactly
what CoT-SC was invented to add. Giving it a ranking step makes it something
other than CoT.
**Consequence:** CoT stays worse than IO, and that is reported as a finding:
*extra computation without a way to reject bad results is actively harmful, not
merely wasted.*
**Status:** valid.

---

## D-13 · Rotate leaked credentials; sanitise `cd.sh` · 2026-09-25 `[commit 2642daf]`

**Problem:** `cd.sh` was tracked in a **public** repo and contained the SSH
password and IITD proxy password, across ≥3 commits.
**Choice:** replace with env-var placeholders; add ignore patterns
(`proxyAuth.txt`, `*.local.sh`, `.env*`, keys, `*.pem`).
**Explicitly recorded:** this stops *re-publishing* but does **not** undo the
exposure — the values remain in git history and in every clone.
**Status of remediation:** ⚠️ **INCOMPLETE.** Verified by hash on 2026-10-17 that
both passwords were **still unrotated**. See `OPEN_ISSUES.md` #1.

---

## D-14 · `.gitattributes` with `eol=lf` · 2026-09-25 `[commit baf521b]`

**Problem:** repo edited on Windows (`autocrlf=true`), executed on Linux. A CRLF
shell script fails with the opaque `$'\r': command not found`.
**Note:** a measurement check showed **0 CR bytes** in worktree, index and HEAD —
nothing was actually broken. This is **preventive**.
**Correction recorded:** an earlier claim of "240 CR bytes in the index" was a
bad measurement (`grep -c` counts lines, with a wrong pattern).
**Status:** valid.

---

## D-15 · Use step entropy as a candidate pruning criterion · 2026-10-17 `[commit a82c813]`

**Trigger:** the user supplied arXiv:2508.03346 (ICLR 2026).
**Problem:** the project's open question is *which vertices can be dropped?*
Marginal contribution answers it exactly but needs an ablation run per vertex —
far too expensive as an operator.
**Choice:** test step entropy as a **cheap surrogate** — it falls out of the same
forward pass at no extra cost.
**Plan:** validate on chains first (GSM8K, MATH-500) where no graph structure
confounds it, then lift to graph vertices.
**Status:** validation done; **lifting to vertices never attempted**. Evidence
now argues against it — see D-20.

---

## D-16 · Always run `high` and `random` controls · 2026-10-17 `[commit a82c813]`

**Reasoning:** "removing 80% of steps barely hurts" is not evidence that entropy
found the redundant steps — it may mean the chain was decorative and *any* 80%
could go. The claim only has content if a different 80% degrades.
**Consequence:** this is what revealed the inversion on GSM8K.
**Status:** valid. Non-negotiable for any future pruning experiment.

---

## D-17 · Stage 3 must be an assistant **continuation** · 2026-10-18 `[commit 1f89b74]` ★

**Problem:** R1-Distill MATH-500 gave a 69.0% baseline against the paper's
88.17%, and **all three strategies collapsed to 20–27%, indistinguishable**.
**Diagnosis:** the original `build_compressed_prompt` opened a **fresh user turn**
with a `Reasoning:` block. The paper places the compressed chain *inside the
think context* so the model resumes its own reasoning. For a model trained to
emit `<think>…</think>`, reading prose in a user message is out of distribution.
**Evidence it was a harness bug not a finding:** entropy separation was healthy
(+0.22 / +0.29 bits, zero degenerate chains) — the ranking worked, what consumed
it did not; and three strategies collapsing *identically* is the signature of a
supplied chain being ignored.
**Choice:** per-prompt `prefills` on the vLLM backend, appended after the chat
template's generation prompt. `build_compressed_prefill(chain, think_tags=True)`.
**Consequence:** MATH-500 low@0.5 went 23.0% → 74.0%. The paper's ordering
(`low > high > random`) appeared.
**Status:** valid. **Prevented publishing a false refutation of an ICLR paper.**

---

## D-18 · Four scorer fixes; **remove** the audit's `substring` rule · 2026-10-18 `[commit 21bdf71]` ★

**Problem:** MATH-500 baseline 19 points below the paper's. Is it reasoning or
grading?
**Method:** manually classified all 26 graded-wrong answers.
**Four real misses fixed:** brace style (`11\sqrt{2}` vs `11\sqrt2`); assignment
prefix (`5` vs `x=5`); trailing unit (`3 treeks` vs `3`); **HTML leakage**
(`<span class="final-answer">448/15625` — the value was correct and our
extractor returned `15625`, because the last-number fallback picks the
denominator out of a bare fraction).
**Rejected:** the audit's `substring` rule, which flipped `\dfrac{\pi}{3}` vs
`\pi`, `7` vs `3, 5, 7`, and `-2` vs `1,-2` — a wrong value, an incomplete
answer and a missed root. **Removed from the audit entirely.**
**Reasoning:** taken at face value it put the corrected baseline at 83% when the
defensible figure was ~78%. A scorer that accepts those is worse than a strict
one that rejects a few valid answers.
**Status:** valid. 14 regression tests cover both the fixes and the false flips
that must still grade wrong.

---

## D-19 · Log stage-1/2 answers per instance · 2026-10-19 `[commit 328aa8f]`

**Problem:** per-instance rows existed only for pruned cells. The baseline was an
aggregate, so a scorer fix lifted the pruned cells while leaving the baseline at
its old grading — **inflating every margin measured against it**.
**Choice:** write rows with `strategy="full"` and `strategy="none"`.
**Consequence on rerun:** MATH-500 baseline 67.0% → **76.0%**, and the low@0.5
margin collapsed from an apparent **+11** to **+1.0**.
**Estimate correction recorded:** the assistant predicted the true margin would be
"nearer +8". It was **+1.0**. The estimate erred in the optimistic direction.
**Status:** valid.

---

## D-20 · Entropy is probably the wrong criterion for graph vertices · 2026-11-16 `[chat]`

**Evidence:** entropy works on long chains (MATH-500, 25.5 steps: ordering holds,
50% tokens free) and **inverts on short ones** (GSM8K, 10.5 steps: high beats low
by 17 points).
**Inference:** GoT vertices are short and dense — a sorted 16-element list, not a
25-step derivation. They sit on the side of the boundary where entropy failed.
**Choice:** do **not** build the coarsening operator on entropy. Prefer
measured per-vertex ablation, and start with structural contraction (which needs
no criterion at all).
**Status:** current working hypothesis. **Hypothesis, not a measured result** —
entropy has never been computed on an actual GoT vertex.

---

## D-21 · Deck format and tooling · 2026-09-25 → 2026-09-26 `[commits afbbd52…9063c3f]`

- Generated programmatically via **pptxgenjs** (`docs/make_deck.js`) so it can be
  regenerated when numbers change. Rejected: hand-editing PPTX.
- Rebuilt in the **departmental academic template** after the user supplied a
  reference deck (title rule + dot motif, Study Summaries with per-paper figures
  and citations, IEEE references).
- **Montserrat** throughout at user request, with the recorded caveat that it is
  not bundled with Office.
- Logo auto-detected from `docs/IITD-_logo.png`; square (220×220) so every
  placement uses a 1:1 box. A wide box with `contain` would letterbox it.
- Graph diagrams drawn as **actual nodes and edges**, not clip art, so "a tree
  cannot have in-degree > 1" is visible while being said.
- QA is **programmatic only** (schema validation + geometry/overflow/overlap
  checks). **No LibreOffice on either machine, so slides were never visually
  inspected.** Recorded as a standing caveat.
**Status:** valid. Deck currently reports pre-rerun numbers — see `OPEN_ISSUES.md` #5.

---

## D-22 · All pre-2026-11-19 R1 entropy results invalid; D-20's evidence withdrawn · 2026-11-19 `[commit c5fa073, 02f77ca]` ★

**Problem:** the R1 chat template pre-opens `<think>`; `extract_thinking` then
returned the whole completion, so the post-think recap and `Final answer`
line became low-entropy "steps". `low` deleted the answer, `high` fed it back
in the stage-3 prefill. Stage 3 also sent a doubled `<think>`. Confirmed on
4/4 problems (`results/diag_thinktag_20261119_174659`).
**Consequence:** the 10-17…10-19 R1 runs, including the GSM8K "inversion" and
the MATH-500 "holds", measured the leak, not entropy. **D-20 rests on them and
has no valid evidence.**
**Choice:** fix extraction and prefill; adopt the official implementation's
prompt and sampling (staymylove/COT_Compresstion_via_Step_entropy @ 48cbfcf);
log both entropy definitions; NoThinking control; flag in-think answer
statements; `\$` scorer fix; regression tests (none existed for the scorer).
**New evidence (262 MATH-500 L4–5 problems):** under the paper's protocol,
low-entropy pruning keeps accuracy, but so do high and random (NoThinking 65%:
the answer section re-solves). With the answer forced right after `</think>`
(ablation), low is never better and on leak-free chains is significantly worse
than high at 80% pruning (22 vs 39 of 101, exact McNemar p = 0.0009).
**Status:** current. Entropy as a pruning criterion is **not supported** on
this model; the evidence points the other way. Single model, single sample;
replicate before generalising. D-20's conclusion (don't build the GoT operator
on entropy) stands, now for a different, measured reason.
