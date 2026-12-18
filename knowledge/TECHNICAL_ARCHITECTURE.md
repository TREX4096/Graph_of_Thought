# TECHNICAL_ARCHITECTURE

> Facts verified against the repository at commit `328aa8f` (2026-10-19).
> Anything not directly verified is marked **[unverified]**.

---

## 1. Package layout

```
got/                          the framework
├── thought.py                Thought = a GRS vertex
├── operations.py             11 operation classes (the GoO vocabulary)
├── controller.py             executes a GoO in topological order
├── prompter.py               AbstractPrompter / AbstractParser + extractors
├── metrics.py                volume and latency by reachability
├── entropy.py                step entropy, segmentation, pruning   [Oct 2026]
├── backends/
│   ├── base.py               AbstractLanguageModel + UsageStats
│   ├── mock.py               free, deterministic, deliberately fallible
│   └── local_models.py       LlamaCppLM / HFLM / VLLMLM
└── tasks/
    ├── sorting/              graphs.py, prompts.py, scoring.py   (5 schemes)
    ├── set_intersection/     graphs.py, prompts.py, scoring.py   (5 schemes)
    └── math_reasoning/       prompts.py, scoring.py              (GSM8K, MATH-500)
```

`tasks/keyword_counting/` and `tasks/document_merging/` exist as **data only** —
no GoO builders were ever written.

### Scripts

| Script | Purpose |
|---|---|
| `generate_data.py` | synthesise sorting / set-intersection / keyword / doc-merge data |
| `download_math_data.py` | fetch GSM8K (1,319) and MATH-500 (500) |
| `run_benchmark.py` | main GoT experiment runner (tasks: sorting, set_intersection) |
| `run_entropy_pruning.py` | 3-stage step-entropy protocol |
| `compare_to_paper.py` | score measured results against the paper's claims |
| `audit_failures.py` | re-grade wrong answers under looser rules, detect scorer strictness |
| `regrade.py` | re-grade saved results with the current scorer (no GPU) |
| `estimate_cost.py` | price a GPU job before submitting it |
| `visualize_graph.py` | draw reasoning graphs + latency/volume plot |
| `run_direct.sh` | run on a plain GPU server (no scheduler, no root) |
| `run_tmux.sh` | full R0–R5 matrix in tmux, survives SSH drops |
| `run_entropy_experiment.sh` | entropy experiment, Qwen-class model |
| `run_entropy_r1.sh` | entropy experiment, reasoning model, longer budgets |
| `fetch_and_run_r1.sh` | download R1 weights then run |
| `remote_check.sh` | one-shot server environment verification |
| `slurm/run_got.sbatch` | SLURM path (**never used** — server has no scheduler) |
| `make_deck.js` | generates the 18-slide PPTX via pptxgenjs |

---

## 2. The two graphs (the core abstraction)

This distinction drove every implementation decision. Confusing them is the most
common error.

```
GoO — Graph of OPERATIONS          GRS — Graph Reasoning STATE
vertices = Operation objects       vertices = Thought objects
static; built by hand upfront      dynamic; built by the engine at runtime
"split, sort, merge, merge"        the 39 actual lists produced
1 per task configuration           1 per input instance
```

One GoO over 100 instances → **one GoO, 100 GRSs**.

---

## 3. Operation vocabulary (`got/operations.py`)

Verified class list:

```
Operation (ABC)   InputOp   Generate   Aggregate   PairwiseAggregate
Improve   Score   KeepBest   KeepBestPerGroup   KeepValid   Selector   GroundTruth
```

### Node/edge creation rules

| Operation | Vertices created | Edges created |
|---|---|---|
| `InputOp` | 1 | none (root) |
| `Generate(k)` | k per input | input → each new (1→k fan-out) |
| `Aggregate(k)` | k, each from **all** inputs | **every** input → each new (m→1) |
| `PairwiseAggregate(k)` | k per adjacent pair | both pair members → each new (2→1) |
| `Improve(rounds, attempts)` | attempts per input per round | input → new |
| `Score` | **0** | **none** — writes `.score` |
| `KeepBest(n)` / `KeepBestPerGroup` | **0** | **none** — returns a subset |
| `KeepValid` / `Selector` | **0** | **none** — filters |
| `GroundTruth` | **0** | **none** — sets `.solved` |

**Only `Generate`, `Aggregate` and `Improve` create vertices** — exactly the
paper's three thought transformations (§3.2).

**The defining rule:** `Aggregate` draws an edge from *every* input ⟹ in-degree
> 1 ⟹ not a tree. This is a theorem, not a preference.

### Execution loop (`Controller.run()`)

```
for op in TOPOLOGICAL-ORDER(GoO):
    parents <- concat(p.thoughts for p in op.predecessors)
    for t in op.EXECUTE(parents, lm, prompter, parser):
        V <- V ∪ {t}
        for p in t.parents:
            E <- E ∪ {(p, t)}
```

Topological order is **mandatory**: with aggregation the GoO is a DAG, so
"written order" is insufficient. Every edge in the system is created in
`Operation._new_thought()` (`operations.py` ~line 127).

---

## 4. The five schemes (per task)

Built by `tasks/<task>/graphs.py`, registered in a `SCHEMES` dict.

| Scheme | Shape | Builder (sorting) |
|---|---|---|
| `io` | single call | `io_goo` |
| `cot` | Generate → Improve → Score | `cot_goo` |
| `cot_sc` | Generate(k) → Score → KeepBest | `cot_sc_goo` |
| `tot` | Generate(k) → Score → KeepBest → [Improve → Score → KeepBest]×(depth−1) | `tot_goo` |
| `got` | split → Generate(k) → KeepBestPerGroup → PairwiseAggregate tree → refine | `got_sorting_goo` |

### GoT sorting GoO (paper Figure 4)

```
Input [64]
  └─ Split (local, no LLM) ──► 4 chunks of 16
       └─ Generate("sort", k=3)        ← ALL FOUR CHUNKS IN ONE BATCHED CALL
            └─ Score (exact, free)
                 └─ KeepBestPerGroup(chunk_index, n=1)   → 4 survivors
                      └─ PairwiseAggregate(k=10)         → Score → KeepBestPerGroup
                           └─ PairwiseAggregate(k=10)    → Score → KeepBest(1)
                                └─ Improve(attempts=10)  → Score → KeepBest(1)
                                     └─ GroundTruth
```

Defaults from the paper: `k=3` per chunk, `k_a=10` per merge, `num_chunks=4`.
`refine_attempts=10` (added 2026-09-25, matches the reference repo).

---

## 5. Deliberate deviations from the reference implementation

These are **intentional** and documented. Do not "fix" them without reading why.

| # | Deviation | Reason |
|---|---|---|
| 1 | Chunk sorts folded into **one batched** `Generate` + `KeepBestPerGroup` rather than 4 separate chains | identical graph, 4 serial calls → 1 batched call; GPU time is the budget |
| 2 | `Improve` creates a **new vertex**, not a literal self-loop | a self-loop makes the graph cyclic and destroys topological ordering; also preserves the audit trail |
| 3 | Refinement pass scores the **incumbent alongside the candidates** | reference ranks only candidates, so a bad refinement can return something worse than its input. With an exact scorer, including the incumbent makes the pass **monotone** |
| 4 | Same treatment given to **ToT** | fairness — see Bug 6 |
| 5 | **CoT deliberately has NO `KeepBest`** | a chain has no selection mechanism by definition; adding one makes it CoT-SC |
| 6 | Prompts are terser than the paper's | paper prompts GPT-3.5; a 7B open model pads with prose and breaks parsing |
| 7 | `cot_sc` selects by **score**, not majority vote | for 64-element lists no two samples ever coincide, so a modal vote is meaningless |

Deviation 3 introduces a fan-in at `Score` (two predecessors). This is **not**
aggregation — no thought is combined with another, only ranked against it.
`n_aggregations` correctly stays 0 for ToT; there is a regression test for this.

---

## 6. Backends (`got/backends/`)

One interface, `AbstractLanguageModel`, so task code never changes.

| Backend | Hardware | Model | Use |
|---|---|---|---|
| `mock` | anything | none | graph-logic validation; free, deterministic, **deliberately fallible** |
| `llamacpp` | laptop CPU | Qwen2.5-1.5B Q4 GGUF | real-but-small end-to-end check |
| `hf` | 1 GPU | Llama-3.1-8B / Qwen2.5-7B | single-GPU, supports 4-bit |
| `vllm` | 1–8 GPUs | up to 70B | **the one used for all real results** |

### MockLM design principle

The mock must be **fallible, not an oracle**. It drops, duplicates and misorders
elements, and **degrades with input length**, reproducing the paper's motivating
failure. A perfect mock would validate nothing.

Its limitation, learned the hard way: mock output *always parses*, so it cannot
catch parse-failure bugs (Bug 5).

### VLLMLM specifics

- `shares_prompt_across_samples = True` — vLLM computes the prompt once and
  samples *n* continuations, so prompt tokens are charged once, not *n* times.
  Without this the cost figures are wrong.
- `enable_prefix_caching=True` by default, with a `TypeError` fallback for older
  vLLM builds. Every GoT prompt shares a long identical prefix
  (instructions + few-shot example), so this collapses prefill to a lookup.
  **This materially changes the method's cost profile versus the paper**, whose
  authors paid per token through a closed API.
- `gpu_memory_utilization` is a fraction of **total** card memory, not free
  memory. On a shared GPU it must be lowered manually. Exposed as
  `--gpu-memory-utilization` (added 2026-09-16; it did not exist before).
- `generate_with_entropy(prompts, ..., prefills=None)` returns per-token entropy
  and supports per-prompt assistant prefill.

Verified on server: **vLLM 0.7.3**, torch 2.5.1+cu121, Python 3.10, CUDA 12.1.

---

## 7. Step entropy (`got/entropy.py`) — added 2026-10-17

Implements Li et al. (arXiv:2508.03346).

```
H(t | c) = − Σ_{w∈V} p(w|c) log₂ p(w|c)          token entropy
H(S_i)   = (1/M_i) Σ_j H(t_ij | c_ij)            length-normalised step entropy
```

**API:** `extract_thinking`, `segment_steps`, `token_entropy`, `measure_steps`,
`select_to_prune(steps, ratio, strategy, seed)`, `apply_pruning`,
`pruning_report`. `StepMeasurement` dataclass carries index, text, n_tokens,
entropy, total_entropy.

**Segmentation:** split on `\n\n` inside `<think>…</think>`, falling back to the
whole string when no think block is present (instruct models never emit them).

**Pruning:** replace a step with `[SKIP]`; consecutive skips collapse to one
marker (otherwise 80% pruning of a 40-step chain leaves 32 markers and saves
little).

### ⚠️ Approximation caveat — must not be dropped

Entropy is computed over the **top-k logprobs, renormalised** (`logprobs=20` by
default), because a serving engine does not expose the full vocabulary. This is
a **lower bound** on true entropy and the error grows with how flat the real
distribution is.

Adequate for **ranking** steps (all pruning needs). **Not** adequate for quoting
absolute entropy values in a report.

---

## 8. Data

### Synthetic (`scripts/generate_data.py`, seed 42 → byte-identical)

| Task | Input | Sizes |
|---|---|---|
| sorting | digits 0–9 **with duplicates** | 32 / 64 / 128 |
| set_intersection | two sets, 25–75% overlap | 32 / 64 / 128 |
| keyword_counting | country mentions | 4 / 8 / 16 sentences |
| document_merging | overlapping NDAs | 4 documents |

### Official (`data/official/`) — mirrored from spcl/graph-of-thoughts

`sorting_032/064/128.csv`, `set_intersection_032/064/128.csv`,
`countries.csv`, `documents.csv`.

**Both CSV schemas are accepted** by `run_benchmark.py` (`_pick()` sniffs
columns case-insensitively):

- ours: `id,length,input,answer`
- official: `ID,Unsorted,Sorted` / `ID,SET1,SET2,INTERSECTION`

### Math (`data/math/`) — added 2026-10-17

`gsm8k_test.csv` (1,319), `math500_test.csv` (500), plus 20-row smoke files.
Sources are **verified reachable** — see `RESEARCH_AND_REFERENCES.md`.

MATH-500 composition: L1:43 L2:90 L3:105 L4:128 L5:134; Algebra 124,
Intermediate Algebra 97, Prealgebra 82, Number Theory 62, Precalculus 56,
Geometry 41, Counting & Probability 38. Some items embed Asymptote (`[asy]`)
diagram code — effectively multimodal problems given to a text model.

---

## 9. Scoring

### Sorting (paper §5.1)

```
error-scope = X + Y
X = Σ sgn(max(b_i − b_{i+1}, 0))        adjacent inversions
Y = Σ_{i=0..9} | count_out(i) − count_in(i) |   multiset violations
```
Both terms needed: X alone scores `[5]` perfectly; Y alone scores the unsorted
input perfectly. Paper clips at `min(error-scope, n)` for plot readability.

### Set intersection (paper §5.2)

```
error-scope = X1 + X2 + Xd
X1 = |C \ (A∩B)|   spurious
X2 = |(A∩B) \ C|   missing
Xd = duplicates    (the LLM expresses a set as a list)
```

### Math (`tasks/math_reasoning/scoring.py`)

`extract_answer` order: last `\boxed{…}` (nested-brace aware) → "answer is"
marker → **bare short expression returned whole** → last number.

`answers_match`: normalise → exact → numeric (handles `\frac`, `a/b`) →
brace-insensitive fallback.

Normalisation strips: HTML tags, `\left`/`\right`, spacing commands, `\text{}`,
`$`, `%`, degrees, thousands separators, trailing `.0`, a leading single-letter
assignment (`x=5` → `5`), and a trailing unit word (`3 treeks` → `3`).
`\dfrac`/`\tfrac` → `\frac`.

---

## 10. Metrics (`got/metrics.py`)

- **Volume** V(t) = number of thoughts with a directed path to `t`.
- **Latency** L(t) = hops to `t` = sequential model calls.

Computed by reachability on the **produced** graph, not assumed from the plan.

Paper Table 2 targets: CoT N/N, CoT-SC N/k ÷ N/k, ToT log N / O(log N),
**GoT log N / N**.

### Health instrumentation (added 2026-09-18)

`graph_summary()` returns `n_invalid` and `invalid_rate`. `run_benchmark.py`
prints a `bad%` column and raises a `PIPELINE WARNING` when parse failures
exceed 30% **or** measured latency falls below 60% of what the graph specifies.

This exists because of Bug 5 — a benchmark that cannot distinguish "the model
did badly" from "the harness did not run" is worse than no benchmark.

---

## 11. Server operations

```bash
# Drive the server from the Windows laptop (key lives in WSL):
wsl.exe -e bash -lc 'ssh -i ~/.ssh/btp_server subhanu@10.208.67.120 "<cmd>"'
```

**No job scheduler** — `sbatch`/`sinfo`/`module` do not exist. `slurm/` scripts
are unused. Use `run_direct.sh --bg` (setsid+nohup) or tmux.

**Conda is not on PATH** in a non-interactive SSH shell. Every script locates
`conda.sh` by searching known bases (`$HOME/Time_series_Diffusion` first) rather
than calling `command -v conda`. This caused a whole matrix to die silently —
see Bug 7.

**Proxy** (`10.10.78.61:3128`) drops frequently; sessions expire and return HTTP
302 on CONNECT. Workaround when it is down: ship commits as a **git bundle** over
SSH (`git bundle create` → `scp` → `git pull /tmp/x.bundle main`). Set
`HF_HUB_OFFLINE=1` during GPU runs so a dropped proxy cannot kill a job.

**GPU etiquette:** the machine is shared. Always `nvidia-smi` first and pin
`CUDA_VISIBLE_DEVICES`; lower `--gpu-memory-utilization` to leave headroom.
Observed budgets used: 0.85 (idle card), 0.65, 0.55, 0.45 (busy card).

---

## 12. Known limitations and edge cases

1. **Top-k entropy** is a lower bound (§7).
2. **`keyword_counting` / `document_merging`** have data but no GoO builders.
3. **`run_benchmark.py --task`** accepts only `sorting` and `set_intersection`.
4. **Document merging cannot be auto-graded** — its score requires LLM judgement
   (redundancy × retention, harmonic mean).
5. **ToT measured latency is a floor, not a constant.** When a refinement is
   rejected in favour of the incumbent, that rewrite is genuinely not on the
   answer's path, so realised latency is shorter. `compare_to_paper.py` expects
   ≥4, not exactly 6.
6. **R2–R5 never completed** — the matrix died 2026-09-25 after R1.
7. **`build_compressed_prompt`** is deprecated and retained only for import
   compatibility; it measures the wrong thing. Use `build_compressed_prefill`.
8. **Montserrat** is not bundled with Office; the deck reflows unless the font is
   installed or embedded.
