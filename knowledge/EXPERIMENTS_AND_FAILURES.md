# EXPERIMENTS_AND_FAILURES

> As of 2026-11-23, repo HEAD `02f77ca`.
> Failures are recorded in as much detail as the successes, because most of the
> real learning in this project came from them.

---

## PART A — Bugs found and fixed

### Bugs 1–4 · pre-2026-09-16 · recorded in `explanation.md` §15

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | few-shot examples leaking into answers | prompt design | tighten the example block |
| 2 | ★ aggregated thoughts scored against the wrong target | merged thought compared to a sub-problem's truth, not the global one | score against the global input |
| 3 | aggregation silently discarding half its input | — | — |
| 4 | grouping metadata lost across the parser | `SortingParser.parse()` built a fresh state dict and dropped `chunk_index`; all chunks fell into one group so `KeepBestPerGroup(n=1)` kept **one chunk and discarded three** | carry `chunk_index` / `_group` through every parse |

Bug 4's lesson, recorded verbatim: *a cost optimisation that changes how work is
grouped silently changes what identifies a group.*

---

### Bug 5 ★ · 2026-09-18 · the graph collapsed silently on the first real-model run

**Symptom.** A complete, plausible-looking table with 0% accuracy everywhere:

```
scheme       acc      err     tokens   calls   batch    vol    lat
io         0.00%    27.34        493     1.0     1.0    1.0    1.0
cot        0.00%    18.32       1106     2.0     2.0    2.0    2.0
cot_sc     0.00%    58.90        811     1.0     1.0    1.1    1.1   <- vol should be 2.0
tot        0.00%    62.45        869     1.1     1.1    1.2    1.2   <- should be 3.0 / 6.0
got        0.00%    23.69       5401     7.0     3.0   17.5    6.8
```

**Why the tempting read was wrong.** "A 7B model is too weak" is plausible — but
ToT executed **1.1 LLM calls against a graph specifying 3**, and latency 1.2
where the structure demands 6. Those are *structural* quantities and cannot
change with model quality. A weak model gives bad answers, not a smaller graph.

**Cause — a three-link chain, none of which raised anything:**
1. `token_budget(n) = 2n + 32` gave a 64-element answer 160 tokens. The digits
   alone need ~192 (measured later: **exactly 3.00 tokens per element**). Any
   preamble ran the generation into the cap.
2. A truncated list has no closing `]`. `extract_list`'s regex required one,
   returned `None`, and the thought was marked `valid=False`.
3. `KeepBest` filtered to `[t for t in inputs if t.valid]` and **returned `[]`**
   when none survived. Every downstream operation then had no inputs.

**Diagnostic signature:** every scheme containing `KeepBest` collapsed; `cot` —
the only multi-call scheme without one — survived.

**Fix:** all three links. `extract_list` salvages a truncated list (dropping the
last number, which may be a half-emitted digit); `KeepBest`/`KeepBestPerGroup`
fall back to the best *invalid* thought rather than returning nothing;
`token_budget` → `3n + 64`. Generation stops at the stop string regardless, so
an unused ceiling costs nothing — **bias budgets high**.

**Lesson:** *a benchmark that cannot distinguish "the model did badly" from "the
harness did not run" is worse than no benchmark, because it produces numbers you
might publish.* The mock backend could never have caught this — mock output
always parses. Guard added: a `bad%` column and a `PIPELINE WARNING` when parse
failures exceed 30% or latency falls below 60% of what the graph specifies.

---

### Bug 6 ★★ · 2026-09-25 · our own ToT baseline was handicapped

**Symptom.** A *healthy* run (parse rate clean, 22/22 structural checks) gave

```
got 8.11  <  cot_sc  <  io  <  tot  <  cot
```

GoT won — but **ToT and CoT both scored worse than plain IO**. A scheme doing
strictly more work, with an exact scorer available, has no business losing to
the trivial control.

**Cause.** In `tot_goo`, each refinement level wired `Score` to the `Improve`
operation only. `KeepBest` therefore ranked the rewrite against nothing and was
forced to accept it even when worse. Since a blind rewrite degrades more often
than it improves, ToT walked *downhill* at every level.

**Why it is the worst kind of bug:** it does not crash, it does not look wrong,
and **it biased the result in the direction we were hoping for.** GoT had
already been given the incumbent-competes treatment; ToT had not. Every extra
point of GoT's margin came from a defect in the baseline.

**Fix.** `sc_l.add_predecessor(current)` — rank the rewrite against the thought
it came from. Also *more faithful* to ToT, whose defining component is a state
evaluator that prunes bad states.

**Effect.** ToT 9.87 → 7.45. **The headline result reversed: ToT now beats GoT.**
Latency also fell 6.0 → ~5.3 (a rejected rewrite is genuinely not on the
answer's path), so `compare_to_paper.py`'s ToT expectation became a floor.

**Lesson:** *audit your baselines at least as hard as your method. A result that
favours your hypothesis is the one you should distrust most, and "the baseline
loses to the trivial control" is the signal that it is broken.*

---

### Bug 7 · 2026-09-25 · the matrix died on `command -v conda`

The tmux plan located conda with `command -v conda`, which finds nothing in a
session launched from a non-interactive SSH command (that environment never
sources `~/.bashrc`). The expression collapsed to
`source /etc/profile.d/conda.sh` and the matrix died on
`python: command not found` **after producing thirteen empty log files**.

Fixed by searching known conda bases and asserting `python` exists and
`import got` works *before* starting GPU work.

---

### Bug 8 ★ · 2026-10-18 · stage 3 asked the wrong question

**Symptom.** R1-Distill on MATH-500: baseline 69.0% against the paper's 88.17%,
and all three strategies collapsing to **20–27%, indistinguishable**.

**Cause.** `build_compressed_prompt` opened a **fresh user turn** containing a
`Reasoning:` block. The paper places the compressed chain *inside the think
context* — after the query, before `</think>` — so the model resumes its own
partial reasoning. For a model trained to emit `<think>…</think>`, reading prose
in a user message is out of distribution.

**Evidence it was a harness bug, not a finding:**
- entropy separation was healthy (+0.22 / +0.29 bits, zero degenerate chains) —
  the *ranking* worked, what consumed it did not;
- three strategies collapsing **identically** is the signature of a supplied
  chain being ignored, not of entropy carrying no signal.

**Fix.** Per-prompt `prefills` appended after the chat template's generation
prompt; `build_compressed_prefill(chain, think_tags=True)`.

**Effect.** MATH-500 low@0.5 went **23.0% → 74.0%**, and the paper's ordering
(`low > high > random`) appeared.

**Significance:** this prevented publishing a false refutation of an ICLR 2026
paper. Before the fix the assistant was close to reporting "four independent
measurements contradict the paper."

---

### Bug 9 · 2026-11-19 · think-tag leak and wrong prompt · commit `c5fa073`

Commit message: *"Fix step-entropy protocol: think-tag leak, official prompt,
scorer, logging."* Made after the official reference implementation
(`github.com/staymylove/COT_Compresstion_via_Step_entropy`) was located.

⚠️ **Detail not captured in the recorded chat history.** A future instance should
read `git show c5fa073` before relying on any pre-Nov-19 entropy numbers — it
likely supersedes parts of Bug 8's fix and the scorer work of `21bdf71`.

---

## PART B — Measurement and reasoning errors (not code bugs)

### B-1 · "There is no dataset to download" — wrong
Claimed 2026-09-15; corrected 2026-09-18. The GoT authors **do** commit their
exact CSVs. Now mirrored in `data/official/`.

### B-2 · "DeepSeek-R1-Distill is already cached" — wrong
Claimed 2026-10-17 from a directory listing. The cache held **39 MB** of config
and tokenizer; the model is ~15 GB. vLLM failed with `Cannot find any model
weights`. **Lesson: check `du -sh`, not `ls`.** The fetch script now verifies
`.safetensors` exist before touching the GPU.

### B-3 · "240 CR bytes in the index" — wrong
`grep -c` counts *lines*, and the pattern was wrong. Actual count: **0 CR bytes**
in worktree, index and HEAD. `.gitattributes` is preventive, not remedial.

### B-4 ★ · The audit's `substring` rule over-flipped
Flagged 34.6% of wrong answers as mis-graded. Manual inspection of all 26 showed
only **4** were real. The rule flipped `\dfrac{\pi}{3}` vs `\pi`, `7` vs
`3, 5, 7`, and `-2` vs `1,-2` — a wrong value, an incomplete answer, a missed
root. Taken at face value it put the baseline at **83%** when the defensible
figure was **~78%**. Rule removed entirely.

### B-5 · The "+8" estimate was wrong
After the scorer fix the assistant estimated the true MATH-500 margin would be
"nearer +8" once the baseline was re-graded. Measured: **+1.0**. The baseline
rose 67% → 76% and ate almost the whole margin. **The estimate erred in the
optimistic direction** — which is why the measurement was taken.

### B-6 · Claiming "GoT compression never attempted" without checking the server
Stated 2026-11-16 and carried into the first draft of `PROJECT_OVERVIEW.md`. In
fact a 20-page `CoarseGoT.pdf` handbook existed, E8A had run on three models, and
a BoN study was complete. **Lesson: check the server and untracked files before
summarising project state.**

---

## PART C — Tooling failures that recurred

### C-1 ★ Heredoc / quoting through SSH — hit at least five times
`ssh host "…heredoc…"` mangles escapes in several ways:
- `\\n` inside a Python string became a literal newline → `SyntaxError: unterminated string literal`
- `\f` became a formfeed, corrupting LaTeX test cases
- `$VAR` expanded **locally** instead of remotely → `--out: expected one argument`
- `{'id':>5}` in an f-string resolved `id` to the builtin → `TypeError`
- nested `'single'` inside `"double"` inside ssh → `unexpected EOF`

**Reliable pattern: write the file locally → `scp` → run it.** Use the `Write`
tool rather than shell heredocs for any non-trivial script.

### C-2 · `git stash -u` destroyed an scp'd script
During a merge conflict, `git stash -u` swept away `run_entropy_r1.sh` (shipped
by scp, not yet committed). A later run failed with `No such file or directory`.

### C-3 · PowerPoint file locking
`docs/Graph_of_Thoughts_BTP.pptx` could not be overwritten while open in
PowerPoint (`EBUSY`). Workaround: write `_v2`/`_v4` alongside and swap later.

### C-4 · The proxy drops constantly
HTTP 302 on CONNECT from `10.10.78.61:3128`. Workaround: ship commits as a **git
bundle** over SSH. Set `HF_HUB_OFFLINE=1` during GPU runs.

---

## PART D — Experiment results

### D-1 · GoT replication (sorting-64, 100 instances, Qwen2.5-7B) — definitive

| Scheme | Error | Tokens | Vol | Lat | Aggr |
|---|---|---|---|---|---|
| IO | 9.83 | 520 | 1.0 | 1.0 | 0 |
| CoT | 10.34 | 1,169 | 2.0 | 2.0 | 0 |
| CoT-SC | 8.17 | 887 | 2.0 | 2.0 | 0 |
| **ToT** | **7.45** | 2,185 | 5.3 | 5.3 | 0 |
| GoT | 8.28 | 7,910 | 20.0 | 9.0 | 15 |

Structural claims reproduce **exactly** (22/22). Quality claim does **not** at 7B.

> ⚠️ **WITHDRAWN (per `HANDOFF_20261120.md`):** the mid-term claim *"naive
> compression 9× cheaper → error 10.50 vs IO 9.83"* **mixed mock and real
> numbers** and must not be repeated. It appears in the deck and in
> `explanation.md`; both need correcting.

**R2–R5 never ran.** The matrix died 2026-09-25 after R1.

### D-2 · Step-entropy on chains — ⚠️ **ALL PRE-2026-11-19 R1 RESULTS ARE INVALID**

> **Cause (`HANDOFF_20261120.md`, finding 2):** the R1 chat template
> **pre-opens `<think>`**. The old code therefore treated the post-`</think>`
> recap and the "Final answer" line as reasoning *steps* — so pruning could
> **leak the answer into the compressed chain**. Every R1 entropy number below,
> and every such number in `DECISION_LOG.md` D-17/D-18 and
> `PROJECT_OVERVIEW.md` §4.2, is affected. Fixed in `c5fa073`.
>
> Also note: the official implementation (`staymylove/…` @ `48cbfcf`) computes
> **−p·ln p of the sampled token**, not the full-distribution entropy this
> codebase originally implemented, and only implements low-entropy masking.

#### Superseded numbers, retained for history only — 2026-10-19

**MATH-500** (25.5 steps/chain), baseline 76.0%:
low@0.5 **77.0%** (+1.0, 52% tokens saved) > high@0.5 74.0% > random@0.5 72.0%.
At 0.8: low 53.0%, high 72.0% — **breaks down**.

**GSM8K** (10.5 steps/chain), baseline 82.0%:
high@0.5 **83.0%** > random 77.0% > low 66.0% — **inverted at every ratio**.

**Conclusion:** the criterion works on long redundant chains and inverts on
short dense ones. **GoT vertices are short and dense**, so this argues against
building the coarsening operator on entropy. ⚠️ Hypothesis — entropy has never
been computed on an actual GoT vertex.

### D-2b ★★ · Hard MATH-500 — the definitive entropy verdict (post-fix)

From `HANDOFF_20261120.md` finding 3. MATH-500 **levels 4–5 only**, 262
problems, R1-7B, after the think-tag fix:

- **Paper protocol:** low@0.5 = full (81%); low@0.8 = 78% — *but high and random
  are equally good*. NoThinking control 65% (the model simply re-solves).
- **Forced-answer ablation, 101 leak-free chains:** low@0.8 **22** correct vs
  high@0.8 **39** correct. **McNemar p = 0.0009.**

> **Conclusion: the entropy criterion is NOT supported.** This is a properly
> controlled, statistically significant negative result — and it supersedes the
> softer "works on long chains, inverts on short ones" reading below.

Context for the gap with the paper: their Table 1 removes only **1.3%** of
tokens on GSM8K and **29.7%** on MATH-500, whereas ours removes **80–86%** at
κ=0.8. The protocols are not measuring the same thing.

### D-3 ★ · E8A — native reasoning length, 2026-11-20 (100 MATH-500 problems)

| Model | Effort | Acc | Reason tok (mean/med/p90) | Steps (mean/med/p90) | Tok/step | Trunc | Time |
|---|---|---|---|---|---|---|---|
| gpt-oss-20b | low | 85/100 | 299 / 164 / 854 | 2.5 / 1 / 8 | 134 | 2% | 0.9 min |
| **gpt-oss-20b** | **medium** | **94/100** | 1221 / 516 / 2207 | 20.7 / 8 / 51 | 69 | 1% | 4.6 min |
| gpt-oss-20b | high | 90/100 | 4997 / 1660 / 15910 | 78.5 / 27 / 228 | 49 | 5% | 15.8 min |
| R1-14B | native | 85/100 | 2016 / 342 / 5799 | 63.6 / 6 / 162 | 43 | 0% | 26.6 min |
| R1-7B | native | 88/100 | 2979 / 894 / 9200 | 96.9 / 13 / 269 | 36 | 1% | 17.9 min |

**medium beats high** — 94% vs 90% on 4× fewer reasoning tokens and 3.4× less
wall time. 20B-medium also beats R1-7B and R1-14B on accuracy *and* tokens.

Engine: vLLM **0.11.0**, env `/DATA/subhanu/environments/gptoss-vllm011`,
`max_tokens 32768`, temp 1.0, seed 0, `gpu_memory_utilization 0.88`.
Every `summary.json` records `git_commit`, `git_dirty` and the rendered prompt.

### D-4 ★ · BoN — accuracy vs inference cost (AIME24 / AIME25 / HMMT25)

Pool of 64 samples × 90 problems, gpt-oss-20b medium. `accuracy / k-tokens`:

| Method | aime2024 | aime2025 | hmmt2025 |
|---|---|---|---|
| Cons@n | 90.0 / 453.3 | 90.7 / 520.6 | 68.7 / 684.7 |
| Mean@n | 74.1 / 453.3 | 72.2 / 520.6 | 48.4 / 684.7 |
| Long@n | 85.3 / 453.3 | 91.0 / 520.6 | 65.3 / 684.7 |
| Short@n | 87.3 / 359.0 | 86.7 / 435.8 | 63.0 / 556.2 |
| Self-Certainty@n | 87.3 / 230.4 | 89.7 / 261.1 | 65.0 / 346.8 |
| **Think@n** | **89.7 / 227.3** | **91.0 / 257.2** | **66.3 / 338.9** |

**Think@n matches Cons@n accuracy at ~half the cost** and beats it on AIME25.
Replicates Fig. 5 of **arXiv:2602.13517**.
Pipeline: `bon_generate.py` → `bon_prefix_scores.py` → `bon_aggregate.py`.

⚠️ Whether Think@n is the project's own contribution or the cited paper's is
**not determinable** from the recorded history. Confirm before claiming it.

### D-5 · Other runs present, contents not analysed
`results/diag_thinktag_20261119_175433/` (think-tag diagnostic, has `diag.json`),
`results/hard_math_cue_20261119_191609/` and `…_free_…` (each with `analysis.txt`
and `math500_test_records.jsonl`).
