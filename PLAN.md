# PLAN.md — HPC Execution & Paper Replication Plan

**Project:** Graph of Thought / Causality-Preserving Graph Coarsening  
**Owner:** Prasoon Raj  
**HPC account:** `subhanu@10.208.67.23`  
**Working directory on HPC:** `/home/subhanu/GOT_Compression/IITD_GOT/Prasoon/Graph_of_Thought`  
**Primary repository:** https://github.com/TREX4096/Graph_of_Thought  
**Target paper:** *Making Slow Thinking Faster: Compressing LLM Chain-of-Thought via Step Entropy*, ICLR 2026, arXiv:2508.03346  
**Paper PDF:** https://arxiv.org/pdf/2508.03346  
**Official paper implementation:** https://github.com/staymylove/COT_Compresstion_via_Step_entropy

> This file is the operating plan for the next Claude Code instance. Treat it as a living document. Update its status, commands, findings, and decisions as work progresses. Do not assume a task is complete merely because it appears here.

---

## 0. Mission and scope

The immediate goal is to **reproduce and validate the static step-entropy CoT-compression experiments from arXiv:2508.03346 on GSM8K and MATH-500**, using the existing Graph_of_Thought repository and the IITD HPC server.

The broader research direction is to understand whether the paper's chain-level entropy criterion can inform **causality-preserving compression/coarsening of Graph-of-Thought (GoT) computation graphs**. Do not jump to graph-level entropy pruning before the chain-level experiment is understood and reproduced.

There are two related but distinct goals:

1. **Paper replication:** reproduce the paper's step segmentation, entropy computation, low/high/random pruning controls, `[SKIP]` replacement, compressed-CoT continuation, answer scoring, and accuracy/token-efficiency measurements on GSM8K and MATH-500.
2. **Project extension:** investigate whether entropy or another measured signal can identify redundant GoT vertices, while preserving graph reachability and causal validity.

Keep results for these goals separate. A successful chain-level replication is not evidence that entropy transfers to GoT vertices.

### Research questions

- Does low-entropy step pruning retain answer accuracy better than high-entropy and random pruning?
- How does the result vary across GSM8K and MATH-500, model families, reasoning-chain lengths, and pruning ratios?
- Are measured token savings real after accounting for the `[SKIP]` placeholders and the final continuation prompt?
- Does the compressed chain actually condition the model's answer generation, or is it ignored due to a prompt/template formatting bug?
- Can step entropy predict the marginal contribution of a GoT vertex? This is a later, separate experiment.

---

## 1. Mandatory first action: audit the current repository and history

Before editing or running anything, inspect the actual checkout on the HPC server. The repository already contains substantial prior implementation. **Do not rebuild existing functionality or overwrite previous experiments.**

Run and record:

```bash
cd /home/subhanu/GOT_Compression/IITD_GOT/Prasoon/Graph_of_Thought

pwd
git status --short --branch
git log --oneline --decorate -20
git remote -v
find . -maxdepth 3 -type f | sort | head -300
```

Read these files first, if present:

- `README.md`
- `PLAN.md` (this file)
- `explanation.md`
- `got/entropy.py`
- `got/tasks/math_reasoning/prompts.py`
- `got/tasks/math_reasoning/scoring.py`
- `scripts/download_math_data.py`
- `scripts/run_entropy_pruning.py`
- `scripts/run_entropy_experiment.sh`
- `scripts/compare_to_paper.py`
- `scripts/regrade.py`
- `DECISION_LOG.md`
- `IMPLEMENTATION_HISTORY.md`
- `OPEN_ISSUES.md`
- `EXPERIMENTS_AND_FAILURES.md`

Also inspect the exact experiment result directories and logs. The historical record says the entropy pipeline, GSM8K/MATH-500 loaders, vLLM entropy generation, and three pruning controls were already implemented. It also records several important bugs and corrections (see Section 9). Verify what is actually present in the current checkout; history documents are not a substitute for checking the code.

### Baseline state known from previous project history — verify against files

- `got/entropy.py` implements newline-based step segmentation, length-normalized step entropy, low/high/random selection, `[SKIP]` replacement, and pruning reports.
- `got/tasks/math_reasoning/` contains prompts and a LaTeX-aware answer scorer.
- `scripts/download_math_data.py` fetches GSM8K and MATH-500.
- `scripts/run_entropy_pruning.py` implements the static three-stage experiment.
- The vLLM backend exposes top-k log-probabilities; entropy computed from top-k probabilities renormalized over the returned top-k is an **approximation/lower bound**, not full-vocabulary entropy. Treat it as a ranking proxy and report it honestly.
- Prior experiment runs exist under `results/`; do not overwrite them.
- Historical work reports a stage-3 continuation bug and scorer/baseline logging fixes. These must remain covered by regression tests.

**Deliverable from this audit:** update the “Current status” table in this plan with verified facts, exact commit hash, available models, datasets, result directories, environment versions, and outstanding issues.

---

## 2. Secure HPC access and credential handling

### 2.1 SSH access

Connect interactively:

```bash
ssh subhanu@10.208.67.23
```

If SSH password authentication is enabled, enter the password only into the SSH client's interactive password prompt. **Never put the SSH password in this plan, source code, shell command, environment file committed to Git, Claude prompt, terminal command history, or Git remote URL.**

Preferred long-term setup is an SSH key with a passphrase, subject to IITD/HPC policy. Do not change server-wide SSH configuration or use `sudo`.

### 2.2 IITD proxy

The proxy command supplied for this machine is:

```bash
python3 iitdproxy.py proxyAuth.txt
```

Before running it:

1. Find and inspect `iitdproxy.py` to understand its expected working directory and the exact format of `proxyAuth.txt`.
2. Do not guess the contents or invent a credential-file format.
3. Keep `proxyAuth.txt` outside the Git repository (prefer a private directory under the account's home directory).
4. Restrict permissions, e.g. `chmod 600 /path/to/proxyAuth.txt`.
5. Enter proxy credentials only in the expected local credential file or interactive prompt, as the script requires. Do not paste them into Claude chat.
6. Confirm `.gitignore` excludes `proxyAuth.txt`, `.env*`, local credential files, keys, and private shell scripts. Verify with `git check-ignore -v`.
7. Never `cat`, print, log, commit, or upload the credential file. Do not include credential values in debugging output.

If the script requires a relative filename, run it from the directory where the protected `proxyAuth.txt` is stored, or use a protected working directory. Do not copy the credential file into the project tree just to satisfy a relative path unless the ignore rule is verified first.

### 2.3 Run the proxy persistently

Use a dedicated tmux session so the proxy remains running independently of the experiment shell:

```bash
tmux new -s iitd-proxy
# In this tmux pane, cd to the directory containing iitdproxy.py
python3 iitdproxy.py /protected/path/proxyAuth.txt
```

If the script specifically requires the literal relative argument `proxyAuth.txt`, use that filename from its protected directory. Leave the proxy process running. Detach with `Ctrl-b`, then `d`.

Check sessions with:

```bash
tmux ls
```

Do not kill the proxy session while downloads or other proxy-dependent operations are in progress.

### 2.4 Open a separate SSH terminal for project work

Open a **new terminal / new SSH connection**:

```bash
ssh subhanu@10.208.67.23
cd /home/subhanu/GOT_Compression/IITD_GOT/Prasoon/Graph_of_Thought
```

Keep proxy and project/experiment shells separate. If the proxy is already running in its own tmux session, do not launch duplicate proxy processes without checking first.

### 2.5 Credential incident — treat as a serious existing risk

The historical `DECISION_LOG.md` records that SSH and proxy passwords were once committed in a public repository in `cd.sh`, and that they were still unrotated at the last recorded check (2026-10-17). Removing them from the current file does **not** remove them from Git history or old clones.

- Ask the owner to confirm whether both credentials have since been rotated.
- If not, rotate them immediately through the appropriate IITD process.
- Do not attempt to recover, display, or reuse any old leaked values.
- Never rewrite public Git history or force-push as a credential-remediation step without explicit owner approval and a coordinated plan.

---

## 3. GPU discovery, availability, and shared-server etiquette

The server is historically a **plain GPU server, not a SLURM cluster**. Previous checks found `sbatch`, `srun`, `sinfo`, and `module` unavailable. Verify current reality rather than installing scheduler clients.

Start with:

```bash
for c in sbatch srun sinfo module; do
  printf "%-8s %s\n" "$c" "$(command -v "$c" || echo unavailable)"
done

nvidia-smi
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv
nvidia-smi pmon -c 1
```

The user said “nvidia-sim”; the intended NVIDIA utility is **`nvidia-smi`**.

Before every substantial model load or experiment:

1. Inspect all GPUs, free memory, utilization, and running processes.
2. Identify which GPU(s) are genuinely available; do not assume GPU 0 is free.
3. Respect other users' jobs. Do not kill, suspend, or interfere with another user's process.
4. Select explicit GPU IDs using `CUDA_VISIBLE_DEVICES` only after confirming availability.
5. Set vLLM memory utilization and maximum concurrent sequences conservatively based on actual free memory.
6. Recheck GPU state immediately before launching. Availability can change between inspection and launch.
7. If no suitable GPU is free, wait or ask the owner; do not repeatedly launch jobs that OOM.

Example inspection (not a command to blindly copy a GPU index from):

```bash
watch -n 5 nvidia-smi
```

For every run, save a snapshot of GPU model, total/free memory, selected device(s), and relevant vLLM memory settings in the run metadata.

---

## 4. tmux is mandatory for long-running work

All long downloads, model servers, inference runs, and experiments must run inside named tmux sessions. Do not rely on a foreground SSH process.

Suggested sessions:

- `iitd-proxy` — proxy process only.
- `got-model` — vLLM server, if the chosen workflow requires a persistent server.
- `got-exp` — experiment orchestration and monitoring.

Useful commands:

```bash
tmux new -s got-exp
tmux ls
tmux attach -t got-exp
tmux detach
tmux capture-pane -t got-exp -p
```

Use a separate tmux window or session for a model server and its client if needed. Keep logs on disk; tmux scrollback is not the experiment record.

Every run should write stdout/stderr to a uniquely named log file, preferably under the corresponding result directory. Record the exact command, timestamp, git commit, model, dataset split/version, random seed, GPU IDs, and package versions.

Do not start duplicate runs if an earlier tmux session may still be active. Inspect `tmux ls`, `ps`, `nvidia-smi`, and output files first.

---

## 5. Git and code-change workflow

The GitHub repository is:

`https://github.com/TREX4096/Graph_of_Thought`

The working tree on the HPC server is:

`/home/subhanu/GOT_Compression/IITD_GOT/Prasoon/Graph_of_Thought`

### Rules

- Work in the existing repository and preserve its history.
- Before editing: `git status --short --branch`; never overwrite uncommitted user changes.
- Do not run `git reset --hard`, `git clean -fd`, or destructive checkout commands.
- Do not use `git stash -u` casually. Historical work lost an SCP'd, uncommitted script this way.
- Prefer creating/editing files locally and transferring with `scp` when shell quoting/heredocs become error-prone. Prior experience showed that heredocs embedded in `ssh "..."` can corrupt backslashes, expand variables on the wrong machine, or turn escapes into control characters.
- Keep generated results, model weights, caches, credentials, and large datasets out of Git unless explicitly intended.
- Run tests and inspect diffs before committing.
- Use focused commits with meaningful messages.
- Push to the configured GitHub remote only after verifying the branch, diff, tests, and absence of secrets/large generated files. Do not force-push.
- If GitHub SSH authentication is not configured on the HPC server, ask the user to configure it or use an approved credential helper. Never ask the user to paste a GitHub token into chat or save it in the repository.

Suggested pre-commit checks:

```bash
git status --short
git diff --check
git diff --stat
git diff
git status --ignored --short
```

Check likely secret files explicitly:

```bash
git check-ignore -v proxyAuth.txt .env .env.local 2>/dev/null || true
```

Do not print secret-file contents during checks.

---

## 6. Paper method to reproduce

Read the paper itself, especially Sections 3 and 4, Appendix C (training details), and Appendix E/F (pruning/reward ablations). The summary below is a guide, not a replacement for the paper.

### 6.1 Step entropy

A generated reasoning chain is segmented into steps:

\[
C=(S_1,S_2,\ldots,S_N)
\]

The entropy of token \(t_{i,j}\), conditioned on the prompt and all preceding generated tokens \(c_{i,j}\), is:

\[
H(t_{i,j}\mid c_{i,j}) =
-\sum_{w\in V}p(w\mid c_{i,j})\log_2 p(w\mid c_{i,j})
\]

The paper's length-normalized step entropy is:

\[
H(S_i\mid S_{<i}) =
\frac{1}{M_i}\sum_{j=1}^{M_i}
H(t_{i,j}\mid c_{i,j})
\]

where \(M_i\) is the number of tokens in step \(i\).

Important implementation details:

- The paper segments the `<think>...</think>` reasoning content using blank-line/newline delimiters (`\n\n`).
- The entropy is computed from the model's token distribution at generation time, not from text alone.
- Preserve token-level log-probability data or sufficient statistics so the step scores can be audited.
- If vLLM returns only top-k logprobs, renormalizing those top-k values gives an approximation. Record `top_k`, the approximation method, and do not call it exact full-vocabulary entropy.
- Keep both raw summed entropy and length-normalized entropy if useful for diagnostics, but use the paper's length-normalized definition for the main ranking.
- Do not silently change segmentation rules. If you test a semantic segmenter, report it as a separate ablation.

### 6.2 Static pruning protocol

For each benchmark example:

1. Generate a complete reasoning trace from the selected reasoning model.
2. Extract the `<think>` content and final answer separately.
3. Segment the reasoning into steps.
4. Compute each step's length-normalized entropy.
5. Rank steps by entropy.
6. For the selected pruning ratio \(\kappa\), replace the \(\kappa N\) selected steps with the literal `[SKIP]` placeholder. Preserve the order and text of all unpruned steps.
7. Feed the compressed chain back to the model in the correct reasoning context and let it generate the final answer.
8. Score the final answer against the ground truth.
9. Record accuracy, thinking tokens, total generated tokens, retained steps, pruned steps, and latency.

The three required strategies are:

- **low:** prune the lowest-entropy steps.
- **high:** prune the highest-entropy steps.
- **random:** prune a uniformly random set of steps.

Also record the unpruned/full-CoT baseline and, where supported, a no-thinking baseline. The high and random controls are mandatory: low-entropy pruning alone cannot establish that entropy is a useful selection criterion.

Use deterministic seeds for random selection and save the selected step indices for each example.

### 6.3 Critical prompt-format requirement

The compressed reasoning must be supplied as an **assistant reasoning continuation/prefill**, in the model's expected think context. Do not put the compressed trace into a fresh user message as ordinary prose.

Previous experiments showed that a fresh user turn containing `Reasoning: ...` caused the model to ignore the supplied trace: all strategies collapsed to similarly poor accuracy. The fix used per-prompt vLLM prefills appended after the chat template's generation prompt (`build_compressed_prefill(..., think_tags=True)`).

Before any full run, inspect and test this path with a few examples. Confirm that:

- The prompt ends at the intended assistant generation point.
- The compressed prefill is placed inside the model's expected `<think>` context.
- The model continues from the supplied retained steps rather than starting a new unrelated chain.
- The final answer extraction remains separate from the reasoning trace.

This is a high-priority regression requirement.

### 6.4 Paper-reported reference numbers

These are reference points from the paper, not guaranteed targets for a different model, prompt, scorer, or inference setup.

**Static pruning, Table 1, DeepSeek-R1-7B:**

| Benchmark | Full-CoT accuracy | Full avg. thinking tokens | Low-entropy result accuracy | Compressed avg. thinking tokens |
|---|---:|---:|---:|---:|
| GSM8K | 78.54% | 298.33 | 80.82% | 294.29 |
| MATH-500 | 88.17% | 3703.83 | 88.17% | 2604.23 |

The paper's Table 1 also reports results for DeepSeek-R1-14B and Qwen3-8B. Consult the PDF directly before reproducing or transcribing additional values.

**Two-stage trained model, Table 3, DeepSeek-R1-7B:**

| Benchmark | Full-CoT accuracy / tokens | SFT accuracy / tokens | SFT + GRPO accuracy / tokens |
|---|---:|---:|---:|
| GSM8K | 78.54% / 298.33 | 78.47% / 169.65 | 79.15% / 168.05 |
| MATH-500 | 88.17% / 3703.83 | 85.92% / 2776.48 | 85.00% / 2439.42 |

The immediate priority is **static pruning on GSM8K and MATH-500**, not reproducing the full two-stage SFT+GRPO training. Treat SFT/GRPO as a later phase after the static pipeline is validated and compute/data feasibility is established.

---

## 7. Experimental plan

Do not begin with the largest possible run. Validate each layer in small, auditable stages.

### Phase A — Environment and smoke tests

- Verify Python, CUDA, PyTorch, vLLM, Transformers, tokenizer, and repository dependencies.
- Verify the selected model files are actually present and complete (not just config/tokenizer cache).
- Check free disk space before downloading weights or datasets.
- Confirm model load and one short generation.
- Confirm logprobs are returned and entropy calculations are finite.
- Confirm the prompt continuation path with `<think>` tags.
- Run unit tests and scorer regression tests.
- Run 2–5 examples from each dataset end-to-end before scaling.

**Gate A:** no full experiment until the model, tokenizer, logprobs, prefill, answer extraction, and scorer all pass.

### Phase B — Dataset verification

Required benchmarks:

- GSM8K test split.
- MATH-500 evaluation set.

The project history says the benchmark data was already downloaded by `scripts/download_math_data.py`; inspect existing files before downloading again.

For each dataset, record:

- Source URL/repository and dataset version/configuration.
- Split name and exact number of examples.
- Any filtering or normalization.
- Stable example IDs.
- Ground-truth answer field and extraction rules.
- File checksum.
- Whether the run uses the full test set or a documented subset.

Do not silently mix GSM8K train/test or MATH train/test. Do not tune prompts or thresholds on the final evaluation set without documenting it. If a 200-example pilot is used, sample deterministically and preserve the selected IDs.

### Phase C — Full-CoT baseline

For each chosen model and benchmark:

- Generate complete reasoning traces.
- Save raw prompt, raw completion, extracted think text, final answer, token IDs/logprobs or entropy inputs, and metadata.
- Measure Pass@1 / exact benchmark accuracy using the same scorer later used for every strategy.
- Measure thinking-token count separately from answer-token count.
- Save per-example records, not only aggregate accuracy.
- Save model generation settings, prompt template, seed, stop conditions, and software versions.

Do not compare a new compressed result against an old baseline aggregate if the scorer has changed. Regrade full and compressed per-instance outputs with the same scorer version.

### Phase D — Static pruning experiment

Minimum pilot matrix:

- Datasets: GSM8K and MATH-500.
- Strategies: full/no-pruning, low entropy, high entropy, random.
- Pruning ratios: begin with 0.5 and 0.8; add 0.1 increments or the paper's full sweep only after the pilot is stable.
- Model: start with a reasoning model already available on the HPC; historical work used `DeepSeek-R1-Distill-Qwen-7B` and `Qwen2.5-7B-Instruct`. Prefer a model that produces genuine, sufficiently long `<think>` traces. Verify the exact local model path before use.
- Pilot size: 20–50 examples per dataset to validate the pipeline, then a fixed larger subset (e.g. 200) and finally the full evaluation set if compute permits.

The prior project plan proposed 200 examples per dataset and ratios 0.5/0.8. Preserve that as the first meaningful pilot if the smoke tests pass, but first check chain lengths and GPU availability.

Required metrics per strategy and ratio:

- Accuracy (%), with numerator and denominator.
- Average and median reasoning/thinking tokens.
- Average and median total completion tokens.
- Token reduction relative to full-CoT baseline.
- Average and median number of steps before/after pruning.
- Fraction of steps replaced with `[SKIP]`.
- Mean/median step entropy and entropy distribution.
- Mean/median latency and throughput.
- Parse failures, generation failures, and scorer failures.
- Per-example correctness and selected/pruned step indices.

Report confidence intervals or bootstrap uncertainty where practical. Avoid claiming small accuracy differences are meaningful without uncertainty analysis.

### Phase E — Analysis and replication report

Create a reproducible comparison table for GSM8K and MATH-500:

- Full CoT.
- Low entropy at each pruning ratio.
- High entropy at each pruning ratio.
- Random pruning at each pruning ratio.
- No-thinking, if implemented.

Plots should include:

- Accuracy vs. pruning ratio.
- Token reduction vs. pruning ratio.
- Accuracy vs. token reduction (efficiency/quality frontier).
- Step entropy distributions for correct vs. incorrect examples, if informative.
- Step-count distributions by dataset/model.

Interpret results separately by dataset. GSM8K and MATH-500 have very different reasoning-chain lengths and token budgets; do not aggregate them into one headline number.

A result where all strategies behave similarly is not evidence for entropy. Investigate chain length, entropy separation, prefill correctness, scorer calibration, and statistical uncertainty.

### Phase F — Optional two-stage training reproduction

Only start after static pruning is robust and the user explicitly confirms compute budget and scope.

The paper's reported training setup includes:

- DeepSeek-R1-Distill-Qwen-7B.
- 130k mathematical training problems (40k DeepScaleR + 90k OpenR1-Math).
- 80% low-entropy pruning to construct compressed-CoT training examples.
- Filtering sequences longer than 4096 tokens, yielding 70k samples.
- SFT: 3 epochs, DeepSpeed ZeRO Stage 2, LoRA rank 16 / alpha 16.
- GRPO: 10k samples, DeepSpeed ZeRO Stage 3, LoRA rank 16 / alpha 32, AdamW, group size 14, KL coefficient 0.04.
- Paper reports 8 GPUs with 80 GB memory each.

Do not assume the IITD server has the same GPU capacity. First inventory hardware and estimate feasibility. If the hardware is insufficient, focus on static pruning and document the training reproduction as out of scope rather than launching an unsafe or doomed job.

---

## 8. Dataset/model and evaluation correctness

### 8.1 Dataset integrity

- Preserve original downloaded data; never overwrite it in place.
- Use stable IDs and deterministic subsets.
- Save checksums and data source/version in metadata.
- Keep train/evaluation splits isolated.
- Do not use benchmark answers in prompts.
- Ensure all strategies evaluate exactly the same examples.

### 8.2 Answer scorer

The scorer must be strict but robust. Historical regression work fixed:

- LaTeX brace-style variants.
- Assignment prefixes such as `x=5`.
- Trailing units such as `3 treeks`.
- HTML leakage around final-answer spans.
- Fraction extraction where a fallback could incorrectly return only the denominator.

A previous permissive substring rule was removed because it incorrectly accepted wrong, incomplete, or ambiguous answers. Do not reintroduce substring matching as a generic fallback.

Maintain regression tests for known false positives as well as valid formatting variants. If the scorer changes, regrade every strategy, including the baseline, from per-instance saved outputs.

### 8.3 Reasoning-chain length risk

Previous experiments found that an instruct model could produce very short traces, leaving too few steps for meaningful pruning. Record mean, median, p10/p90, and zero/one-step rates before running the full matrix.

If chains are too short, switch to a suitable reasoning model rather than treating a null result as a refutation of the paper. Record the model change as a separate experiment.

### 8.4 Entropy approximation

The current vLLM implementation may use top-k logprobs. Record:

- top-k value;
- whether probabilities are renormalized over top-k;
- log base;
- whether special tokens are included;
- token-to-step boundary mapping;
- treatment of prompt tokens vs generated tokens;
- whether stop tokens and final-answer tokens are excluded.

Never compare absolute entropy values across models or different top-k settings as if they were directly calibrated. Ranking within a chain is the primary use unless validated otherwise.

---

## 9. Existing project decisions and lessons — do not regress

The uploaded `DECISION_LOG.md` and `IMPLEMENTATION_HISTORY.md` are authoritative historical context. Read them in full. Key decisions relevant to this plan:

1. **MockLM is deliberately fallible, not an oracle.** Mock results validate control flow only; they are never model-quality results.
2. **Batch sibling work.** Batch independent prompts where possible instead of serial batch-of-one calls.
3. **Graph refinement creates a fresh vertex**, preserving the predecessor/audit trail and topological order.
4. **No SLURM assumption.** This server was found to be a plain GPU server. Verify commands, then use the direct/tmux workflow.
5. **Qwen2.5-7B-Instruct was previously the default**, but it may produce too-short chains. `DeepSeek-R1-Distill-Qwen-7B` was used for later entropy experiments.
6. **The reference GoT tasks and the entropy paper benchmarks are distinct.** Keep their datasets, metrics, and claims separate.
7. **Official GoT CSVs exist** under `data/official/`; inspect before regenerating.
8. **Final GoT refinement is monotone** by scoring the incumbent alongside candidates. This is a documented deviation from the reference implementation.
9. **ToT must be able to reject worsening refinements.** A previous missing predecessor connection reversed the headline result and materially inflated GoT's apparent advantage.
10. **CoT deliberately has no KeepBest selection step.** Adding one would change the baseline definition.
11. **The paper's final corrective pass exists** as an improvement/scoring/keep-best stage; preserve its ablation flag.
12. **Use `nvidia-smi` and explicit GPU memory budgets.** vLLM's default memory utilization previously risked claiming more memory than was free.
13. **tmux runner and conda lookup must work in non-interactive SSH shells.** Verify Python and `import got` before starting GPU jobs.
14. **Never trust aggregate-only baselines.** Save per-instance full and no-pruning answers so scorer fixes can be applied consistently.
15. **Stage 3 is an assistant continuation/prefill.** A new user message containing the compressed reasoning is wrong for the tested reasoning model and caused a severe false result.
16. **Do not restore permissive substring scoring.** It created false positives.
17. **Preserve parser grouping keys** such as `chunk_index` and `_group`; their loss previously silently collapsed groups.
18. **Use local file creation + `scp` for complex scripts** instead of deeply escaped heredocs inside SSH commands.
19. **Do not use `git stash -u` casually.** It previously swept away an SCP'd but uncommitted script.
20. **Credential leak remediation is incomplete in the recorded history.** Verify rotation; keep all secrets out of Git and all AI prompts.

### Current working hypothesis from the latest recorded decision

The 2026-11-16 decision log says entropy appeared useful on longer MATH-500 chains but inverted on shorter GSM8K chains in an earlier analysis. It is therefore a **hypothesis**, not a settled conclusion, that entropy may be unsuitable for short/dense GoT vertices. Do not implement entropy-guided graph-vertex pruning on faith. First reproduce the chain-level result carefully, then compare entropy with measured per-vertex marginal ablation. Structural level contraction is a separate graph-coarsening candidate.

---

## 10. Results directory and run reproducibility

Use a unique directory per run. Never overwrite a prior result directory.

Suggested structure:

```text
results/
  step_entropy/
    <date>_<model>_<dataset>_<split>_<n>_<seed>/
      config.json
      environment.txt
      git_commit.txt
      gpu_snapshot.txt
      command.txt
      run.log
      per_example.jsonl
      summary.json
      failures.jsonl
      plots/
```

Each `per_example.jsonl` record should contain at least:

- dataset, split, stable example ID;
- model identifier and tokenizer identifier;
- prompt/template version;
- generation settings and seed;
- full raw output and extracted reasoning/final answer (subject to storage/privacy policy);
- step boundaries and step token counts;
- step entropy values and entropy approximation metadata;
- selected strategy, pruning ratio, selected step indices;
- compressed reasoning/prefill metadata;
- final answer and ground truth;
- correctness and scorer version;
- input/output/thinking token counts;
- latency and failure/error information.

If raw prompts or completions are too large, store them in separate per-run files and retain stable references in JSONL. Never store credentials in run metadata.

After every run, write a short human-readable `REPORT.md` containing: question, setup, exact command, result, caveats, interpretation, and next experiment.

---

## 11. Implementation order and acceptance gates

| Order | Task | Acceptance gate |
|---|---|---|
| 0 | Audit repository, git state, prior runs, models and datasets | Verified inventory written into this plan |
| 1 | Confirm SSH/proxy/tmux workflow and GPU availability | Stable access; no secrets in repo; GPU/process state understood |
| 2 | Validate environment and model loading | Model generates; logprobs available; no incomplete model cache |
| 3 | Validate dataset files and deterministic IDs | Correct splits/counts/checksums recorded |
| 4 | Run unit tests and scorer regressions | Tests pass; no known scorer false positives |
| 5 | Run 2–5-example end-to-end smoke test | Full → entropy → prune → assistant continuation → score works |
| 6 | Run fixed pilot on GSM8K and MATH-500 | Per-example outputs and all controls saved |
| 7 | Diagnose chain length, entropy separation and strategy ordering | No prompt/scorer/parser bug; limitations documented |
| 8 | Scale to full evaluation where resources permit | Reproducible full benchmark results |
| 9 | Write replication report and compare to paper | Differences explained; no unsupported claims |
| 10 | Only then consider SFT/GRPO and GoT graph extension | Explicit compute budget and research question approved |

### Current status — audited 2026-11-19 (≈16:55–17:30 IST)

All server facts below were checked over SSH (key `~/.ssh/btp_server`; host ed25519 key matched the copy trusted in the Windows `known_hosts`). Server: Ubuntu 20.04.6, kernel 5.15, 144 CPU cores, 1 TB RAM, NVIDIA driver 535.261.03 / CUDA 12.2. No `sbatch`, `srun`, `sinfo` or `module`; `conda` is not on the PATH.

| Item | Status | Evidence / location |
|---|---|---|
| Git working tree / branch | ✅ HPC on **`328aa8f`**, `main`, clean (fast-forwarded 2026-11-19 from `f2f8952` via a git bundle; the server can't reach GitHub, so `origin/main` there still says "ahead 4" until the next fetch) | Before the fast-forward, 7 modified + 4 untracked files were hash-verified identical to `328aa8f` and copied to `…/Prasoon/worktree_backup_20261119/`. Old `stash@{0}` (on `a82c813`) left untouched. `328aa8f` also adds a stray `a.exe` (83 KB) |
| Existing GoT framework | ✅ **60/60 tests pass** (CPU, new env, 2026-11-19) | `got/`, `tests/` (`test_graph.py`, `test_robustness.py`, `test_scoring.py`) |
| Math scorer regression tests | ✅ Added 2026-11-19 (`21bdf71` had claimed 14 cases but never committed any): the D-18 fixes, the false positives that must still grade wrong, plus a **strict xfail** for a newly found false positive: comma stripping makes `12` match the tuple `1,2` (not fixed) | `tests/test_math_scoring.py` |
| Think-tag fix + logging | ✅ Implemented 2026-11-19, **uncommitted** (laptop and HPC copies identical): `extract_thinking` stops at `</think>`; `join_prefill` avoids a second `<think>`; `--system-prompt none` is the new default for the entropy runner; per-instance `{tag}_records.jsonl` (raw outputs, steps + entropies, pruned indices, prefill, batch latency) and a `meta` block in the summary (git commit + dirty flag, entropy approximation, rendered prompt examples). **103 passed, 1 xfailed** on the HPC env | `got/entropy.py`, `got/backends/local_models.py`, `scripts/run_entropy_pruning.py`, `tests/test_entropy_protocol.py` |
| Entropy module | Present; identical on laptop and HPC | `got/entropy.py` (blob matches `328aa8f`) |
| GSM8K data | Present; row count / IDs not yet validated | `data/math/gsm8k_test.csv`, 712011 B, sha256 `9727e43b75a1e9da…` |
| MATH-500 data | Present; row count / IDs not yet validated | `data/math/math500_test.csv`, 380341 B, sha256 `93c176dfe82ad5f2…` |
| Prior GSM8K runs | 5 entropy runs; latest is n=100: full 82%, low/high/random @0.5 = 66/83/77%, @0.8 = 36/78/57% → **high > low** | `results/entropy_r1_20261019_230422/gsm8k_test_*` |
| Prior MATH-500 runs | Same run, n=100: full 76%, low/high/random @0.5 = 77/74/72%, @0.8 = 53/72/62% → low best only @0.5, by a margin within noise | `results/entropy_r1_20261019_230422/math500_test_*` |
| Results backup | ✅ All 67 files in `results/` copied off the server; checksums verified | Laptop: `results/hpc_backup_20261119/results.tar.gz` + `SHA256SUMS.txt` (excluded from git) |
| Stage-3 continuation fix | In code at `328aa8f` (`build_compressed_prefill`, vLLM `prefills`); **not re-tested** | `got/tasks/math_reasoning/prompts.py`, `got/backends/local_models.py` |
| ❌ **Think-tag bug: CONFIRMED 2026-11-19** | The R1 chat template ends the prompt with `<｜Assistant｜><think>\n`, so in **4/4** stage-1 outputs there is no opening `<think>`. `extract_thinking` (`got/entropy.py:72`) therefore returns the **whole output**, so `</think>`, the post-think recap and `Final answer: \boxed{…}` become "steps". The recap steps are the **lowest-entropy** steps (answer line ranked lowest of 11 and lowest of 5 on GSM8K), so `low` pruning removes the answer while `high` keeps it and **hands the model its own answer in the prefill**. Example GSM8K #0: low@0.5 answered 30 (wrong); high@0.5 prefill literally contained `Final answer: \boxed{18}` and answered 18. Stage 3 also sends `<think>\n<think>\n…`, sometimes with a stray `</think>` mid-chain. **All earlier R1 entropy results (10-17, 10-18, 10-19), including the GSM8K inversion and the MATH-500 "holds", are invalid as a test of the paper, and so is D-20, which rests on them** | `results/diag_thinktag_20261119_174659/diag.json` (GPU 1, 4 problems, git `328aa8f`) |
| Other deviations from the paper | System prompt "Do not add explanations…" on every call (DeepSeek advises none); stage-1 `MAX_TOKENS=4096` vs the paper's ~3.7k mean on MATH-500 (truncation likely); stage-3 answer capped at 256 tokens; token savings ignore `[SKIP]` and answer tokens; random pruning reuses one seed for every chain; raw outputs, pruned indices and latency not saved | `local_models.py:56`, `run_entropy_r1.sh`, `run_entropy_pruning.py` |
| Scorer and regrading fixes | In code at `328aa8f`; **tests not run** | `got/tasks/math_reasoning/scoring.py`, `scripts/regrade.py` |
| Python environment | ✅ **Rebuilt 2026-11-19** at `/DATA/subhanu/environments/GOTComp-cu121`: Python 3.10.22, torch 2.5.1+cu124, vLLM 0.7.3, transformers **4.49.0** (pinned; pip first pulled 5.20, which disables torch < 2.6), tokenizers 0.21.4, huggingface_hub 0.36.2, numpy 1.26.4. `pip check` clean. Run with `ENV_NAME=/DATA/subhanu/environments/GOTComp-cu121`. The old env (deleted with `/DATA/subhanu/Time_series_Diffusion`) is gone | Freeze: `$ENV/pip_freeze_20261119.txt`; logs: `…/Prasoon/setup_logs/` |
| tmux CUDA library trap | ⚠️ The tmux server's global env has `LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64…`, whose old `libnvJitLink` breaks `import torch` (`undefined symbol __nvJitLinkComplete_12_4`). Fixed for this env only, by a conda hook that puts the env's bundled nvjitlink first | `$ENV/etc/conda/activate.d/zz_nvjitlink.sh` (+ `deactivate.d`) |
| HPC model cache | ✅ **R1-Distill-Qwen-7B re-downloaded 2026-11-19**: 2/2 safetensors shards, 339/339 tensors readable. Qwen2.5-7B not cached | `~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-7B` |
| HPC GPU capacity | 2× RTX A6000 48 GB. At audit: GPU 0 had 34.2 GB free (user `nikita` 2 GB; Maori uvicorn server on this account 12.4 GB). **GPU 1 idle, 48.7 GB free** | `nvidia-smi`; recheck before every launch |
| Disk | `/home` 545 GB free; `/DATA` 3.4 TB free | `df -h` |
| Proxy session | ✅ Running since 2026-11-19 17:04 (started by the owner); GitHub, Hugging Face and PyPI reachable | tmux `iitd-proxy`. Setup work ran in tmux `got-setup` |
| Credential hygiene | ⚠️ `~/proxyAuth.txt` is world-readable (mode 664) → should be `chmod 600`. Whether the leaked passwords were changed is **unconfirmed** | D-13 / `OPEN_ISSUES.md` #1 |

**Fix verified 2026-11-19** (`results/diag_thinktag_20261119_175433`, GPU 1, no system prompt): 4/4 problems have no answer text among the steps, and every stage-3 prompt has exactly one `<think>` and one `</think>`. **New problem:** our `COT_PROMPT` ("put each step on its own line… Final answer:") makes R1 do most of its working *after* `</think>`. The think part was 210–592 chars in 3 of 4 problems (3–6 steps), with 557–882 chars of worked solution after it. Pruning therefore acts on a short preamble. Fix: adopt the official prompt (below).

#### Official implementation compared (staymylove/COT_Compresstion_via_Step_entropy @ `48cbfcf`, 2025-08-08; read only, nothing run)
| Aspect | Official code | Ours |
|---|---|---|
| Prompt | user turn only, no system prompt: "The following is a math problem: [Math Problem] {problem} Your task is to solve it step by step. Please put your final answer in \boxed{}." | Formatting-heavy `COT_PROMPT` (now without the system prompt) |
| Sampling | temp 0.6, **top_p 0.95**, **max_tokens 32768** | temp 0.6, top_p 1.0, max_tokens 4096 |
| Reasoning span | tokens before `</think>` (same as our fix). A chain with no `</think>` raises an exception and is **silently dropped** from evaluation (survivorship bias) | Text before `</think>`; truncated chains kept |
| Token "entropy" | **−p·ln p of the sampled token only** (`compute_neg_plogp`). `top_logprobs=5` is requested but unused, so this is **not** the paper's Eq. (sum over the vocabulary) | Top-20 renormalised distribution entropy, base 2 (closer to the paper text) |
| Step split | on a token exactly equal to `'ĊĊ'` (byte-level `\n\n`). **Unverified** whether vLLM's API returns that form or decoded `"\n\n"`; if decoded, nothing splits. Steps are also stored as dict keys, so duplicate step texts collapse | Character-level split on `\n\n` |
| Masking | `int(n·ratio)` lowest; each step → `[SKIP]` individually, delimiter lost (`[SKIP][SKIP]…`); **only `low` implemented** (random commented out, no `high`) | `round(n·ratio)`; consecutive `[SKIP]` collapsed; low/high/random |
| Stage 3 | template (ends `<think>\n`) + masked chain + `\n</think>\n\n`, then **free generation** up to 32768 tokens; graded with `math_verify.parse` + Hendrycks `competition_math` | Same placement, but forced `Final answer:` and 256-token cap; own scorer |
| Token count | compressed count includes the `[SKIP]` tokens | Kept-step tokens only |
| Versions / state | vLLM 0.8.5; no GSM8K/MATH-500 eval scripts (defaults point to DeepScaleR / AIME); `build_complete_thinking_dataset.py` has a **syntax error** (missing comma, line 400), so it does not run as published | vLLM 0.7.3 |

**Aligned with the official protocol 2026-11-19 (uncommitted, 108 passed + 1 xfail):** official prompt (`OFFICIAL_COT_PROMPT`, now the default), top-p 0.95, 16k stage-1 budget (official: 32k), free stage-3 generation (`--stage3 free`: chain + `\n</think>\n\n`, 4k answer budget), both entropy scores logged per step (`H_dist_bits` = paper formula, ranking default; `H_sampled_nats` = official code; `--entropy` switches the ranking), truncated chains kept and reported separately. `run_entropy_r1.sh` defaults raised to 16384 / 20480.

**Diagnostic v2** (`results/diag_official_20261119_180320`, real pipeline, 2 problems per dataset, GPU 1, all exits 0):
- Plumbing correct: one `<think>` and one `</think>` per stage-3 prompt; no post-`</think>` text among the steps; 0/4 truncated.
- Chain length now matches the paper's scale: MATH-500 mean **4428 tokens / 140 steps** (paper 3704 tokens); GSM8K 348 tokens / 5 steps (paper 298).
- The two entropy definitions agree closely here: Spearman 0.93–1.0 per chain; on the 276-step chain, 131 of 138 low@0.5 picks are shared.
- ⚠️ **Inherent leak in the paper's protocol (not a pipeline bug):** R1 sometimes writes `**Final Answer** \boxed{…}` *inside* the think block (MATH #1, last step). It was **high**-entropy (rank 267/276), so `low` pruning keeps the answer and `high` drops it, biasing results toward the paper's claim. The official code behaves the same. Proposed: keep the protocol faithful, but log per chain whether the think block states the answer and which strategies kept that step, and report results with and without such chains.
- ⚠️ **The stage-2 "answer only" control is broken for R1:** 0/4. The template opens `<think>` and 96 tokens cut the model off mid-thought, so this measures truncation, not "no reasoning". A proper no-thinking baseline would prefill an empty/closed think block (the official code has such a line commented out).
- Accuracy on n=2 is meaningless (all cells 100%).

**Both diagnostic issues fixed 2026-11-19 (uncommitted, 116 passed + 1 xfail):**
- *Answer stated in think:* `states_answer()` (`scoring.py`) flags steps with `final answer` / `\boxed{`, or "answer is X" where X matches the chain's own answer. Per chain `answer_steps`; per pruned cell `answer_steps_kept`. CSV columns `answer_in_think` / `answer_step_kept`; summary reports accuracy without such chains and how often each strategy kept the answer step. The protocol itself is unchanged (faithful to the paper).
- *No-reasoning control:* for think-tag models stage 2 now uses the same prompt with the think block pre-closed by `NO_THINKING_TEXT` ("Okay, I think I have finished thinking.", the official code's commented-out line, a.k.a. NoThinking), then a free answer under the 4k budget. Instruct models keep the old answer-only prompt.

**Pilot launched 2026-11-19 18:13 IST:** `results/pilot_r1_official_20261119_181312`, first 50 problems of each dataset, GPU 1, ratios 0.5/0.8, low/high/random, `--batch 50`. Uncommitted diff saved alongside (`uncommitted.diff`).

**Pilot GSM8K result (n=50, exit 0, 18:16 IST):** chains 482 tokens mean (paper 298), **4.7 steps** (median 4), 0 truncated, 0 with the answer inside `<think>`. The two entropy definitions pick the same steps (median Spearman 1.0).
- ❌ **Scorer false negative found:** LaTeX escaped dollar `\$` is not stripped (`normalise_answer` handles only a bare `$`), so `\$460`≠460, `\$16.00`≠16, `\$104`≠104, `\$20.00`≠20. It affects every cell unevenly. Regraded (analysis only, repo scorer unchanged):

  | cell | as graded | with `\$` removed |
  |---|---|---|
  | full | 35/50 | **39/50 (78%; paper 78.54%)** |
  | none (NoThinking) | 40 | 42 |
  | low@0.5 / high@0.5 / random@0.5 | 34 / 39 / 35 | 39 / 41 / 40 |
  | low@0.8 / high@0.8 / random@0.8 | 38 / 39 / 38 | 42 / 42 / 41 |
- **Interpretation (provisional):** on GSM8K no strategy is distinguishable from another or from the full chain (as graded: all paired McNemar p ≥ 0.125). The model re-solves the problem in its answer section (~300 answer tokens in every cell, NoThinking included), so pruning a ~5-step think block barely matters. This matches the paper's GSM8K row (low@0.8 80.8% vs full 78.5%) but is **not** evidence for entropy specifically, because high and random do just as well. Earlier claims (D-20) of a GSM8K "inversion" are not reproduced.

**Pilot MATH-500 result (n=50, exit 0, 18:32 IST):** chains 3228 tokens mean (median 1308, p90 9825, max 16384; paper 3704), 80.9 steps (median 17); 1 truncated; **25/50 state the answer inside `<think>`**. Entropy definitions agree (median Spearman 0.98; 96% of low@0.5 picks shared). `\$` fix changes cells by 0 or +1.

| cell | acc (n=50) | answer step survived (of 25) | acc on the 25 chains without one |
|---|---|---|---|
| full | 43 (86%; paper 88.17%) | – | 23 |
| none (NoThinking) | 41 (82%) | – | 23 |
| low / high / random @0.5 | 40 / 42 / 43 | 11 / 22 / 16 | 22 / 22 / 23 |
| low / high / random @0.8 | 40 / 43 / 42 | 5 / 12 / 6 | 23 / 24 / 22 |

- In-think answer statements are mostly **low**-entropy here, so `low` pruning removes them most often. The leak favours `high`/`random`, so the raw table is biased *against* low. On the 25 leak-free chains all cells are 22–24/25.
- No paired difference is significant (all exact McNemar p ≥ 0.25).

**Key limitation: the pilot has almost no headroom.** NoThinking scores within 4 pp of full reasoning on MATH-500 (and *above* it on GSM8K), because R1 re-solves the problem in its answer section after `</think>`. Only **3/50 problems per dataset** are reasoning-dependent (full right, NoThinking wrong), and every strategy gets essentially all of them right. The pilot therefore cannot confirm or refute the paper's claim. This also matters for interpreting the paper: "pruning 80% of the think block barely hurts" is expected whenever the answer section can re-derive the result, independent of the selection criterion.

Datasets verified: `gsm8k_test.csv` 1319 rows, `math500_test.csv` 500 rows (levels 1–5: 43/90/105/128/134). The pilot used the first 50 rows of each.

**Scorer `\$` fix applied and pilot regraded (2026-11-19):** `scripts/regrade.py --write` → `*_regraded.csv` (originals untouched). GSM8K full 70→**78%**, other cells +4…+10 pp; MATH-500 0…+2 pp. Still no significant difference between strategies.

**Committed (local branch `entropy-protocol-fixes`, not pushed):** `c5fa073` (protocol fixes, official prompt, scorer, logging, tests), `02f77ca` (`--levels`, `--reuse-stage1`; NoThinking follows the stage-3 mode). HPC checkout is on `02f77ca`, clean; the earlier uncommitted copies were verified identical and backed up to `…/Prasoon/worktree_backup_20261119_b/`. PLAN.md, `knowledge/` and the CRLF-only data diffs are intentionally **not** committed (PLAN.md contains the server username/IP and the owner's own edits; the repo is public).

**Headroom experiment launched 19:16 IST** (GPU 1, commit `02f77ca`, clean): all **262** MATH-500 level-4–5 problems.
- Run A `results/hard_math_free_20261119_191609`: official protocol (free stage 3).
- Run B `results/hard_math_cue_20261119_191609`: **same stage-1 chains** (`--reuse-stage1`), forced answer (`--stage3 cue`, 256 tokens), so the model cannot re-solve after `</think>`. This is a deviation from the paper and is reported as an ablation.

#### Headroom experiment result (2026-11-19, both runs exit 0; commit `02f77ca`; GPU 1)
262 MATH-500 level-4–5 problems; chains 4197 tokens mean (median 2838, p90 10381), 115.5 steps (median 65); 15 truncated; **161/262 state the answer inside `<think>`**. Both entropy definitions agree (median Spearman 0.98, 96% shared low@0.5 picks). Stage-1 chains are byte-identical in A and B.

| cell | A: official (free answer) | B: forced answer (ablation) | B, 101 leak-free chains |
|---|---|---|---|
| full | 213 (81%) | 213 (81%) | 71 |
| none | 171 (65%) | **31 (12%)** | 15 |
| low / high / random @0.5 | 213 / 219 / 208 | 178 / 191 / 179 | 41 / 51 / 42 |
| low / high / random @0.8 | 205 / 196 / 212 | 137 / 145 / 149 | **22 / 39 / 29** |
| answer step kept @0.5 (of 161) | low 63 / high 129 / random 90 | same | – |
| answer step kept @0.8 | low 28 / high 65 / random 45 | same | – |

- **A (the paper's protocol):** low-entropy pruning keeps accuracy (low@0.5 = full, 81%; low@0.8 78%, −3 pp, n.s.), consistent with the paper's headline, but high and random do just as well (no paired difference p < 0.09, all problems or leak-free). The official protocol cannot attribute the robustness to entropy: the answer section re-solves (NoThinking 65%).
- **B (forced answer: accuracy depends on what the pruned chain contains):** low is never better than the controls. On leak-free chains, **low@0.8 22/101 vs high@0.8 39/101, discordant 4/21, exact McNemar p = 0.0009** (survives Bonferroni over 8 tests); low vs high @0.5 p = 0.064 (all problems p = 0.029). Low-entropy steps appear to carry *more* of the result than high-entropy ones; this is the **opposite** of the paper's mechanism.
- Leak confound: low prunes the in-think answer statement far more often than high/random, which biases the all-problem numbers against low. The leak-free subset removes that, and low is still worst.
- Caveats: one model (R1-Distill-Qwen-7B), one sample per problem (temperature 0.6), MATH levels 4–5 only, top-20 entropy approximation, mode B deviates from the paper; per-instance outputs saved for re-analysis.

**Next:** steps 1–5 of the fix are done (rows above). Remaining: (6) re-run the diagnostic with the fixed code, then a small pilot on both datasets. Still open and not yet approved: per-chain random seeds, token-saving accounting that counts `[SKIP]` and answer tokens, the stage-1 `MAX_TOKENS` budget, the `run_entropy_r1.sh` default of GPU 0, and the comma false positive. Note that `run_entropy_r1.sh` defaults to `CUDA_VISIBLE_DEVICES=0`; always set it explicitly.

---

## 12. How Claude Code should operate

Claude Code is expected to work directly in the HPC checkout when the user has established the SSH/remote development session. It should not silently fall back to running GPU experiments on the local laptop.

### Operating rules

- First confirm `hostname`, `pwd`, and repository root. Never assume a shell is on the HPC server.
- Use the exact project directory specified at the top of this file.
- Keep proxy and experiment sessions separate.
- Use tmux for every long-running process.
- Check `nvidia-smi` before every GPU-heavy job.
- Inspect existing processes and result directories before launching.
- Do not use `sudo`, install a scheduler client, kill other users' processes, or change system configuration.
- Do not expose or request passwords in chat. Let the user type SSH credentials into the terminal prompt. Keep proxy credentials in the protected file format expected by `iitdproxy.py`.
- Never commit credentials, model weights, caches, datasets, logs, or generated results unless explicitly requested.
- Do not fabricate success. Report exact commands, exit codes, logs, test results, and output paths.
- Do not claim a run is complete until its process exited successfully and expected output files are validated.
- If a long run is interrupted, inspect partial outputs and resume safely; do not overwrite or blindly rerun.
- Ask before destructive operations, force pushes, credential rotation, deleting results, or modifying shared/system-level settings.
- Explain meaningful design decisions and update `DECISION_LOG.md`, `IMPLEMENTATION_HISTORY.md`, and this `PLAN.md` after each milestone.
- Keep code changes focused and tests close to the modified behavior.
- Before pushing, show the branch, diff summary, test outcome, and files to be committed.

### First instruction to the new Claude Code session

**Do not start coding or launching experiments immediately.** First complete Section 1 (repository audit), then establish the secure HPC workflow in Section 2–4, inspect the previous experiment artifacts, and return a concise verified status report plus the proposed first smoke-test command. Only proceed to the smoke test after the user can see what will run and on which GPU.

---

## 13. References

### Primary paper and official implementation

- Li et al., *Making Slow Thinking Faster: Compressing LLM Chain-of-Thought via Step Entropy*, ICLR 2026: https://arxiv.org/abs/2508.03346
- PDF: https://arxiv.org/pdf/2508.03346
- Official implementation: https://github.com/staymylove/COT_Compresstion_via_Step_entropy

### Existing project

- Project repository: https://github.com/TREX4096/Graph_of_Thought
- GoT reference implementation: https://github.com/spcl/graph-of-thoughts

### Project-local historical sources

- `DECISION_LOG.md`
- `IMPLEMENTATION_HISTORY.md`
- `explanation.md`
- `EXPERIMENTS_AND_FAILURES.md`
- `OPEN_ISSUES.md`
- prior `PLAN.md` in Git history

When using external code, inspect its license and dependencies before copying. Prefer learning from the authors' implementation and adapting the relevant method into this repository's existing abstractions rather than wholesale replacing the project.

---

## 14. Definition of done

The immediate replication milestone is complete only when:

1. The GSM8K and MATH-500 dataset versions/splits are recorded and verified.
2. Full-CoT and compressed-CoT per-example results are saved.
3. Low-, high-, and random-entropy pruning are compared at identical ratios and on identical examples.
4. The compressed chain is demonstrably supplied as an assistant continuation in the intended think context.
5. The scorer is validated and applied consistently to every strategy.
6. Accuracy, token counts, compression ratios, latency, failure rates, and uncertainty are reported.
7. The result can be reproduced from a documented command/configuration and exact Git commit.
8. Deviations from the paper and resource limitations are explicit.
9. The report distinguishes a faithful reproduction, a partial reproduction, and a project-specific extension.

**Do not optimize for matching the paper's headline numbers at the expense of methodological correctness. The goal is a defensible experiment, including a negative or mixed result if that is what the data supports.**
