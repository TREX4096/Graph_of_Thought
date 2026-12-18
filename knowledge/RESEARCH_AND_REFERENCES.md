# RESEARCH_AND_REFERENCES

> **Verification key**
> ✅ **verified** — fetched or downloaded successfully during the work
> 📄 **in repo** — PDF or extracted text present locally
> ⚠️ **needs recovery** — cited from memory, not re-fetched; confirm before publishing

---

## 1. Core reasoning-structure lineage

### Graph of Thoughts — **the paper being replicated**
- Besta, Blach, Kubíček, et al., *Graph of Thoughts: Solving Elaborate Problems with Large Language Models*, **AAAI 2024**
- `arXiv:2308.09687` ✅ 📄 (`graph_of_thoughts.pdf`, text at `.paper_text/graph_of_tought.txt`)
- Reference implementation: `github.com/spcl/graph-of-thoughts` ✅ (fetched 2026-09-18)

**Used for:** everything. Sections that mattered most:
- §3.1 — edge definition (`(t1,t2)` means t1 was *direct input* to t2) → the
  causality constraint the whole project rests on
- §3.2 — three transformations → the operation vocabulary
- §3.3 — *"use cases such as sorting use simple local scoring functions"* →
  exact Python scorers, free and zero-variance
- §4.5 — GoO vs GRS → the two-graph architecture
- §5.1 — merge-sort decomposition, error-scope formula, Figure 4 hyperparameters
  (k=3 per chunk, k_a=10 per merge)
- §5.2 — set intersection; error-scope with the `Xd` duplicate term
- §6 — latency/volume Table 2 → `metrics.py` and the structural claims
- §7.1 — *"Due to budget restrictions, we focus on GPT-3.5"* → the decision to
  replicate claims rather than digits
- §7.3 — *"break down a task to the point where the LLM can solve it correctly
  for the majority of time using a single prompt"* → the decomposition design rule

**Files consulted in the reference repo** (via GitHub API + raw):
`examples/sorting/sorting_032.py`, `graph_of_thoughts/operations/graph_of_operations.py`,
`graph_of_thoughts/operations/thought.py`, and the `examples/` directory listing.

### Tree of Thoughts
- Yao, Yu, Zhao, et al., *Tree of Thoughts: Deliberate Problem Solving with LLMs*, **NeurIPS 2023**
- `arXiv:2305.10601` ⚠️ 📄 (`tree_of_thoughts.pdf`, `.paper_text/tree_of_tought.txt`)
- Code: `github.com/princeton-nlp/tree-of-thought-llm` ⚠️ (named in `INSTRUCTION.md`, never fetched)

**Used for:** the ToT baseline — thought generator / state evaluator / search
algorithm mapped onto `Generate` / `Score` / `KeepBest`. The one-parent
constraint is the limitation GoT removes.

### Chain-of-Thought
- Wei, Wang, Schuurmans, et al., *Chain-of-Thought Prompting Elicits Reasoning in LLMs*, **NeurIPS 2022**
- `arXiv:2201.11903` ⚠️ 📄 (`chain_of_thought.pdf`, `.paper_text/chain_of_tought.txt`)

**Used for:** the CoT baseline; the GSM8K 18%→57% figure on PaLM-540B; and
critically the **emergence threshold** (~10B parameters), which explains why our
7B results differ from the paper's and why `cot` scores below `io`.

### Self-Consistency (CoT-SC)
- Wang, Wei, Schuurmans, et al., **ICLR 2023** · `arXiv:2203.11171` ⚠️
- Not one of the four project PDFs, but the baseline both ToT and GoT measure
  against. Its two limitations (no local exploration; voting needs a small answer
  space) justified selecting by **score** rather than majority vote.

### Multimodal Chain-of-Thought
- Zhang, et al., **TMLR 2024** · `arXiv:2302.00923` ⚠️ 📄 (`multimodal_chain_of_thought.pdf`)
- In the project's four-paper set; orthogonal (adds vision, not structure).
  Covered in `explanation.md` §5. Did not influence implementation.

---

## 2. Compression literature (Axis 1)

### Step entropy — **the paper driving current experiments**
- Li, Zhong, Zheng, Wen, Xu, Cheng, Zhang, Xu, *Making Slow Thinking Faster:
  Compressing LLM Chain-of-Thought via Step Entropy*, **ICLR 2026**
- `arXiv:2508.03346` ✅ (abstract + HTML v2 fetched 2026-10-17)

**Used for:** `got/entropy.py` in full — the entropy definition, `\n\n`
segmentation, the `[SKIP]` token, the low/high/random comparison, and the
three-stage protocol in `run_entropy_pruning.py`.

**Their reported numbers (static 80% low-entropy pruning, Table 1), used as our
comparison baseline:**

| Model | Benchmark | Acc (full → pruned) | Tokens (→, reduction) |
|---|---|---|---|
| DeepSeek-R1-7B | GSM8K | 78.54 → 80.82 | 298.33 → 294.29 (↓1.3%) |
| DeepSeek-R1-7B | MATH-500 | 88.17 → 88.17 | 3703.83 → 2604.23 (↓29.7%) |
| DeepSeek-R1-7B | AIME 2024 | 63.33 → 56.67 | ↓36.3% |
| Qwen3-8B | MATH-500 | 91.37 → 91.13 | ↓27.0% |

Trained (SFT+GRPO) R1-7B: GSM8K 79.15% (−44% tokens), MATH-500 85.00% (−35%).

**Noted ambiguity in the paper:** the pruning procedure uses Eq. 2 (unnormalised
sum) while Definition 1 introduces Eq. 3 (length-normalised) as the one to use;
the paper does not say which the experiments used. **We use length-normalised.**
Their limitations section also flags sensitivity to segmentation choice.

### Chain of Draft
- Xu, Xie, Zhao, He, 2025 · `arXiv:2502.18600` ✅ (verified via web search 2026-09-25)
- Caps each reasoning step to ~5 words; reports **7.6% of CoT tokens** retained.
- **Used for:** the Axis-1 row on deck slide 6 and the proposed graph analogue —
  compact vertex encoding (run-length encoding a sorted chunk).

### TokenSkip
- Xia, Li, Leong, et al., 2025 · `arXiv:2502.12067` ✅
- Prunes low-utility tokens from a chain; controllable ratio.
- **Used for:** the TokenSkip → vertex-ablation analogue.

### Coconut (continuous latent reasoning)
- Hao, Sukhbaatar, Su, Li, Hu, Weston, Tian, 2024 · `arXiv:2412.06769` ✅
- ICLR 2025; code `github.com/facebookresearch/coconut` ✅
- **Used for:** the latent-aggregation proposal. ⚠️ **Caveat recorded:** Coconut
  requires *training*, which conflicts with the project's inference-only framing.
  The most speculative row on the Proposed Approach slide.

### Survey
- *Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models*, **TMLR 2025** ⚠️
- Index: `github.com/Eclipsess/Awesome-Efficient-Reasoning-LLMs` ✅
- Also surfaced: `github.com/fscdc/Awesome-Efficient-Reasoning-Models` ✅,
  Sketch-of-Thought (EMNLP 2025) ⚠️, O1-Pruner 2025 ⚠️
- **Used for:** establishing that the field is young (most work Jul 2024 – Jul 2025)
  and that *all of it compresses a step, none reduces the number of steps*.

---

## 3. Graph reduction (Axis 2)

### Spectral coarsening
- Loukas, *Graph Reduction with Spectral and Cut Guarantees*, **JMLR 20(116), 2019** ⚠️
- **Used for:** the gap statement — coarsening guarantees assume edges encode
  *similarity*; a reasoning-graph edge encodes *causality*, so they do not transfer.
  **This is the project's contribution claim.** Never read in depth; cited only.

### GNN coarsening
- Huang, et al., *Scaling Up Graph Neural Networks Via Graph Coarsening*, **KDD 2021** ⚠️
- Cited on the literature slide; dropped from the final bibliography when the
  Axis-1 column was expanded.

---

## 4. Infrastructure

### vLLM / PagedAttention
- Kwon, Li, Zhuang, et al., **SOSP 2023** · `arXiv:2309.06180` ✅
- **Used for:** the inference engine. Three properties that mattered:
  continuous batching; PagedAttention (2–4× more concurrent sequences);
  **prefix caching**, which collapses the shared instruction+few-shot prefix to a
  lookup and thereby *cancels the cost objection the GoT paper raises in §7.3*.
- Verified on server: **vLLM 0.7.3**.

---

## 5. Datasets

| Dataset | Source | Status |
|---|---|---|
| GSM8K test (1,319) | `raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl` | ✅ downloaded 2026-10-17 |
| MATH-500 (500) | `huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl` | ✅ downloaded 2026-10-17 |
| GoT official CSVs | `raw.githubusercontent.com/spcl/graph-of-thoughts/main/examples/…` | ✅ downloaded 2026-09-18 |
| Synthetic | `scripts/generate_data.py --seed 42` | ✅ reproducible |

GSM8K answers are marked with `#### `; MATH-500 answers come from the `answer`
field or the last `\boxed{…}`.

**Other datasets named in the entropy paper, not used by us:** DeepScaleR (their
pruning-ratio study and 40k training samples), OpenR1-Math (90k training),
AIME 2024 / 2025, MMLU subsets (their Appendix G).

---

## 6. Models

| Model | Status | Notes |
|---|---|---|
| `Qwen/Qwen2.5-7B-Instruct` | ✅ cached | default; **ungated** |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | ✅ cached (15 GB) | downloaded 2026-10-17 after a **false assumption** that it was already present — only 39 MB of config/tokenizer existed |
| `meta-llama/Llama-3.1-8B-Instruct` | not used | gated |
| `gpt2`, `TinyLlama-1.1B-Chat-v1.0` | present | someone else's; unused |

**Tokenizer measurement (Qwen2.5, 2026-09-25, offline):** a 64-element sorted
list = **192 tokens, exactly 3.00 per element** (digit, comma, space). Run-length
encoded = 50 tokens → **3.8×**, measured, not estimated. The sort prompt is 334
tokens, so ~142 tokens per call are instructions + few-shot example.

---

## 7. Tooling

| Tool | Use |
|---|---|
| `pptxgenjs` (npm) | deck generation (`docs/make_deck.js`) |
| `python-pptx` | programmatic geometry/overflow QA of the deck |
| `markitdown[pptx]` | deck content verification |
| `huggingface-cli` | model downloads |
| tmux | durable runs on a scheduler-less server |
| git bundle | shipping commits over SSH when the proxy is down |

---

## 8. To recover before publishing

1. ⚠️ Confirm arXiv IDs and venues for ToT, CoT, CoT-SC, Multimodal-CoT — cited
   from memory, PDFs are local but metadata was not re-verified.
2. ⚠️ Loukas JMLR volume/number — cited as 20(116), 2019; verify.
3. ⚠️ *Stop Overthinking* survey — no arXiv ID was confirmed; only the title and
   TMLR 2025 venue.
4. ⚠️ Sketch-of-Thought, O1-Pruner — surfaced in search, never verified.
5. ⚠️ TokenSkip author list — `Xia, Li, Leong, et al.` taken from a search
   snippet, not the paper.
