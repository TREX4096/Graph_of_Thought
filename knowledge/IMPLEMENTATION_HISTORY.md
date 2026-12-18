# IMPLEMENTATION_HISTORY

> Chronological build log. Commit hashes are traceable; `[chat]` marks work
> discussed and done in session but folded into a later commit.

---

## Phase 0 — Before the recorded chat history · 2026-09-14 → 09-16

| Commit | Date | Content |
|---|---|---|
| `69fb48a` | 09-14 | Initial commit |
| `bdf9d98` | 09-14 | "ff" |
| `ac1306c` | 09-14 | Fix paper filenames: `tought` → `thought` |
| `54dfdaf` | 09-14 | Untrack `INSTRUCTION.md` |
| `8983d8e` | 09-16 | "aswd" |

By the end of this phase the repository already contained: the `got/` framework
(thought, operations, controller, prompter, metrics), three backends, the
sorting task with all five schemes, the set-intersection task with `io` + `got`
only, `generate_data.py`, `run_benchmark.py`, `estimate_cost.py`,
`visualize_graph.py`, SLURM scripts, 46 tests, and a long `explanation.md`.

**Bugs 1–4 were found and fixed in this phase** and are recorded in
`explanation.md` §15 — see `EXPERIMENTS_AND_FAILURES.md`.

---

## Phase 1 — Documentation, task wiring, server reality · 2026-09-15 → 09-18

### 2026-09-15 `[chat]`
- Explained CoT, the autoregressive bottleneck, the emergence threshold.
- **Found:** `set_intersection` implemented but unreachable from
  `run_benchmark.py` (hard-coded `sorting`, hard-coded `sorting_error_scope`).
- Generalised the task registry (`load_row`, `build`, `error_scope`, `max_score`).
- Added `cot_intersection_goo`, `cot_sc_intersection_goo`,
  `tot_intersection_goo` + an `improve` prompt. Verified all five schemes run on
  both tasks and sorting is byte-identical to before.
- Added to `explanation.md`: **§0** LLM primer for beginners, **§17** GoT paper
  section-by-section walkthrough, **§18** datasets, **§19** models and vLLM,
  **§20** HPC runbook.

### 2026-09-16 `[chat]`
- Established there is **no job scheduler** on the server.
- Wrote `scripts/run_direct.sh` — setsid+nohup, conda auto-detect, GPU memory
  auto-budget from `nvidia-smi`, `--bg` mode.
- Added `--gpu-memory-utilization` and `--max-num-seqs` to `run_benchmark.py`
  (they did not exist; vLLM's 0.90 default would have claimed 44 GB of a card
  with 36 GB free).
- Rewrote `explanation.md` §20 as a two-path runbook (Path A SLURM / Path B plain
  server) with a §20.0 "nothing requires root".

### 2026-09-18 — `59fc624` "Fix silent graph collapse; official datasets; node/edge docs"
- **Bug 5 found and fixed** (see failures doc).
- Downloaded the official GoT CSVs to `data/official/`; added `_pick()` schema
  sniffing.
- Added `explanation.md` **§21** (node/edge construction algorithm) and **§22**
  (replication protocol, run matrix R0–R5, acceptance criteria).
- Added `tests/test_robustness.py` (10 tests) → 56 total.

---

## Phase 2 — Fairness, tooling, presentation · 2026-09-25 → 09-26

### `42d827d` "Refinement pass, tmux matrix runner, paper comparison"
- `Improve` gained an `attempts` parameter (best-of-k refinement).
- Final corrective pass added to both GoT graphs, `--refine-attempts` (0 = off).
- **Monotonicity deviation:** incumbent scored alongside candidates.
- `scripts/run_tmux.sh` — full R0–R5 matrix in tmux.
- `scripts/compare_to_paper.py` — mechanised claim checking, split into
  PIPELINE HEALTH / STRUCTURAL / EMPIRICAL.
- 58 tests.

### `baf521b` "Fix ToT baseline fairness; add .gitattributes"
- **Bug 6 found and fixed.** ToT 9.87 → 7.45; **headline result reversed**.
- `compare_to_paper.py` ToT expectation changed from constant 6.0 to floor 4.0.
- `.gitattributes` with `eol=lf`.
- 60 tests — the count that has held since.

### `2642daf` "Remove credentials from cd.sh; ignore secret files"
- Credential leak found in a public repo; `cd.sh` sanitised; ignore patterns added.

### `9e294b1` "Fix conda lookup in run_tmux.sh; add remote_check.sh"
- **Bug 7 found and fixed** — `command -v conda` finds nothing in a
  non-interactive tmux-over-SSH shell; the generated plan collapsed to
  `source /etc/profile.d/conda.sh` and the whole matrix died on
  `python: command not found` after writing thirteen empty log files.
- Now searches known conda bases and asserts `python` + `import got` before
  starting GPU work.

### `ec6bc66` — removed a stray `.got_fix.bundle` that `git add -A` had swept in.

### Deck work · `afbbd52` → `9063c3f`
- `afbbd52` — first deck, 10 slides, pptxgenjs generator.
- `b10d1d5` — reworked after the user supplied the real project title and team:
  new palette, cost-problem slide, naive-compression slide, bibliography. 12 slides.
- `43c60e6` — node/edge construction slide, next-steps slide, R1 results,
  Montserrat. 14 slides.
- `d66f557` — **corrected the vertex-compression figure from an estimated ~6× to
  a measured 3.8×** using Qwen2.5's own tokenizer.
- `acad8ca` — rebuilt in the departmental academic template after the user
  supplied a reference deck. 16 slides.
- `ff10824` — full verbatim speaker scripts on slides 2–9; fonts up ~2pt; bullet
  indent 27pt → 10pt.
- `a93eca3` — Motivation and Challenges Faced slides. 18 slides.
- `9063c3f` — IIT Delhi crest wired in (square 1:1 placements).

---

## Phase 3 — Step entropy · 2026-10-17 → 10-19

### `a82c813` "Add step-entropy CoT compression: GSM8K, MATH-500, entropy module"
New files:
- `got/entropy.py` — segmentation, length-normalised step entropy, low/high/random
  selection, `[SKIP]` pruning, `pruning_report`.
- `got/tasks/math_reasoning/` — `prompts.py`, `scoring.py` (LaTeX-aware matching).
- `scripts/download_math_data.py` — GSM8K + MATH-500.
- `scripts/run_entropy_pruning.py` — the three-stage protocol with controls.
- `generate_with_entropy()` on `AbstractLanguageModel`, implemented in `VLLMLM`
  (top-k logprobs) and `MockLM` (synthetic uneven entropy for GPU-free testing).

### `f2f8952` "Add PLAN.md and the entropy experiment runner"
- `PLAN.md` — status, four next steps, risk table. **Flagged the instruct-model
  short-chain risk before the run confirmed it.**
- `scripts/run_entropy_experiment.sh`.

### `ee922de` "Add fetch-and-run for the R1 entropy experiment"
- After `Cannot find any model weights` — the R1 cache held 39 MB of config and
  tokenizer, not the 15 GB model. Script now checks free space, downloads, and
  **verifies `.safetensors` exist before touching the GPU**.

### `1f89b74` "Fix stage 3: continue the assistant turn instead of asking anew"
- **The most consequential fix in Phase 3.** Per-prompt `prefills` on the vLLM
  backend; `build_compressed_prefill(chain, think_tags=True)`;
  `--think-tags` / `--no-think-tags`.
- `build_compressed_prompt` deprecated but retained for import compatibility.

### `21bdf71` "Fix scorer: HTML, assignment prefixes, units, brace style"
- Four extraction/matching fixes; `substring` rule **removed** from the audit.
- `scripts/regrade.py` — re-grade saved results, no GPU.
- 14 new scorer test cases.

### `328aa8f` "Log stage 1 and 2 answers per instance so the baseline is re-gradable"
- Stage 1 and 2 now write per-instance rows (`strategy="full"` / `"none"`).
- `regrade.py` closing note fires only for runs predating the change.

---

## Experiment runs on record

| Directory | Date | Model | Outcome |
|---|---|---|---|
| `results/matrix_20260925_085511` | 09-25 | Qwen2.5-7B | early, superseded |
| `results/matrix_20260925_090134` | 09-25 | Qwen2.5-7B | R1 with **buggy ToT**; GoT appeared +17.8% ahead |
| `results/matrix_20260925_112052` | 09-25 | Qwen2.5-7B | **R1 definitive**; R2–R5 never ran (session died) |
| `results/entropy_20261017_171729` | 10-17 | Qwen2.5-7B-Instruct | GSM8K 4.1 steps, MATH-500 8.9 steps; **inverted** |
| `results/entropy_r1_20261017_172628` | 10-17 | — | **failed**: no model weights |
| `results/entropy_r1_20261017_194853` | 10-17 | R1-Distill-7B | broken stage 3; all strategies collapsed 20–27% |
| `results/entropy_r1_20261018_104735` | 10-18 | R1-Distill-7B | stage 3 fixed; low@0.5 74.0%, baseline not re-gradable |
| `results/entropy_r1_20261019_230422` | 10-19 | R1-Distill-7B | **definitive**: scorer + baseline logging both fixed |

---

## Small details that will matter later

1. **`shares_prompt_across_samples = True`** on `VLLMLM` — vLLM computes the
   prompt once for n samples. Without it, cost accounting is wrong.
2. **`enable_prefix_caching`** has a `TypeError` fallback for older vLLM builds,
   so a version difference cannot kill a queued job.
3. **`KeepBestPerGroup` depends on grouping keys surviving the parser**
   (`chunk_index`, `_group`). Losing them silently collapses four chunks into one
   group — this was Bug 4.
4. **`num_chunks` must be a power of two** for the binary merge tree; validated
   with an explicit raise.
5. **Stop strings deliberately exclude `]`** — the parser needs the closing
   bracket.
6. **`run_benchmark.py` catches per-instance exceptions** so one bad instance
   cannot kill a multi-hour run; failures are recorded and skipped.
7. **`correct` is `produced == answer` OR `error_scope == 0`** — set intersection
   is order-insensitive, and for sorting the two are equivalent.
8. **`estimate_cost.py` runs the real GoO on the mock backend**, so prompt and
   batch counts are exact; only throughput is modelled.
9. **Repeated tooling failure:** heredocs through `ssh "…"` mangle escapes
   (`\\n` → literal newline, `$VAR` expanding locally, `\f` → formfeed). The
   reliable pattern is **write a file locally → `scp` → run it**. This bit at
   least five times.
10. **`git stash -u` during a merge conflict swept away an scp'd-but-uncommitted
    script**, causing a later run to fail with `No such file or directory`.
