# PROJECT_OVERVIEW

> **Audience:** a new Claude Code instance picking this project up cold, plus the
> project owners. Written 2026-11-19 from the full Claude Chat history
> (2026-09-14 → 2026-11-16) and the repository at commit `328aa8f`.
>
> **Reading order:** this file → `TECHNICAL_ARCHITECTURE.md` → `OPEN_ISSUES.md` →
> `NEXT_STEPS.md`. The rest are reference.

---

## 1. Identity

**Title:** Causality-Preserving Graph Coarsening for Efficient LLM Reasoning

| | |
|---|---|
| Prasoon Raj | 2023EE10708 |
| Nikhil Bansal | 2023EE10787 |
| PhD guide | Subhanu Halder |
| Supervisor | Prof. Sandeep Kumar |
| Department | Electrical Engineering, IIT Delhi |
| Repository | `github.com/TREX4096/Graph_of_Thought` (**public**) |
| Server path | `~/GOT_Compression/IITD_GOT/Prasoon/Graph_of_Thought` |

B.Tech project (BTP), Semester 7. A mid-term review deck exists at
`docs/Graph_of_Thoughts_BTP.pptx` (18 slides).

---

## 2. What the project is trying to do

**One sentence:** graph-structured LLM reasoning (Graph of Thoughts) is more
accurate but ~15× more expensive than direct prompting; compress the reasoning
graph — fewer vertices, fewer tokens per vertex — without destroying the causal
dependencies that carry information to the answer.

### The cost factorisation (central idea)

```
cost  ≈  |V|  ×  tokens-per-vertex
          │              │
          │              └── Axis 1: chain-compression literature acts here
          └── Axis 2: graph coarsening acts here  ← our contribution
```

The claim is that the two axes are **orthogonal**, so savings multiply. This is
an *assumption*, explicitly untested (see `OPEN_ISSUES.md` #7).

### The constraint that makes it a research problem

In a reasoning graph, an edge `(a, b)` means **a's text was literally the input
that produced b** — causality, not similarity. Classical graph coarsening
(Loukas, spectral methods) preserves spectral/cut properties and merges
*similar* vertices. Those guarantees do not transfer. The invariant here is
**reachability to the final thought**.

Two constraints were specified (never implemented):

- **C1 Reachability** — every surviving vertex retains a directed path to `t*`.
- **C2 No spurious causality** — contract `a` and `b` only if the merged content
  is derivable from `parents(a) ∪ parents(b)`.

---

## 3. Three phases, and honest status

| Phase | Status |
|---|---|
| **1. Replicate** — rebuild GoT + 4 baselines on one engine | ✅ complete |
| **2. Measure** — establish what is true, locate the cost | 🟡 partial (R2–R5 never ran) |
| **3. Compress** — the actual contribution | 🟠 specified (CoarseGoT.pdf); E8A run; `Contract` unbuilt |

> ### ⚠️ The single most important fact for a new instance
>
> **The CoarseGoT method is fully specified but largely unbuilt.**
>
> `CoarseGoT.pdf` (20 pages, Nov 2026, **untracked**) specifies the contribution
> in detail: a new `Contract(T_i, T_j)` graph operation, a learned pairwise
> scorer predicting downstream loss, paired-intervention supervision, adaptive
> (not fixed-ratio) behaviour, and experiments E0–E8 targeting ICML.
>
> **What has run:** E8A only (native reasoning length, gpt-oss-20b ×3 efforts +
> R1-7B/14B), plus a separate best-of-n study. **No `Contract` operation exists
> in `got/operations.py`.** E0–E7 have no results directories.
>
> *Correction of record:* an earlier draft of this file stated that GoT
> compression "has never been attempted", written on 2026-11-16 without checking
> the server or untracked files. That was wrong — see
> `EXPERIMENTS_AND_FAILURES.md` B-6.

---

## 4. Headline measured results

### 4.1 GoT replication — sorting, 64 elements, 100 instances, Qwen2.5-7B-Instruct

Run `R1`, 2026-09-25, `results/matrix_20260925_112052/R1_sorting_64/`.

| Scheme | Error scope | Tokens | Volume | Latency | Aggregations |
|---|---|---|---|---|---|
| IO | 9.83 | 520 | 1.0 | 1.0 | 0 |
| CoT | 10.34 | 1,169 | 2.0 | 2.0 | 0 |
| CoT-SC | 8.17 | 887 | 2.0 | 2.0 | 0 |
| **ToT** | **7.45** | 2,185 | 5.3 | 5.3 | 0 |
| GoT | 8.28 | 7,910 | 20.0 | 9.0 | 15 |

Parse-failure rate 0.0% across all schemes.

**Four findings:**

1. **Structural claims reproduce exactly** — 22/22 automated checks. GoT reaches
   volume 20 at latency 9 and is the only scheme with non-zero aggregations.
2. **The quality claim does NOT reproduce at 7B.** ToT beats GoT by 11.1% using
   3.6× fewer tokens. GoT still beats direct prompting (+15.8%).
3. **Cost is concentrated** — ~65% of GoT's budget is in aggregation (each merge
   emits a full-length list; there are 15).
4. **Naive compression fails** — stripping the graph 9× cheaper raises error from
   3.20 → 10.50, *worse than no reasoning structure at all* (IO = 9.83).

> Finding 2 only emerged after fixing a defect in **our own** ToT baseline that
> had been inflating GoT's margin by ~18 points in our favour. See
> `EXPERIMENTS_AND_FAILURES.md` → Bug 6.

### 4.2 Step-entropy chain compression — 2026-10-19 final run

`results/entropy_r1_20261019_230422/`, DeepSeek-R1-Distill-Qwen-7B, 100 problems.

**MATH-500** (25.5 steps/chain):

| Strategy | ratio | Accuracy | vs full | Tokens saved |
|---|---|---|---|---|
| full | — | 76.0% | — | — |
| none | — | 3.0% | −73.0 | 100% |
| **low** | 0.5 | **77.0%** | **+1.0** | 52.1% |
| high | 0.5 | 74.0% | −2.0 | 48.5% |
| random | 0.5 | 72.0% | −4.0 | 51.0% |
| low | 0.8 | 53.0% | −23.0 | 84.8% |
| high | 0.8 | 72.0% | −4.0 | 81.1% |

**GSM8K** (10.5 steps/chain): full 82.0%, low@0.5 66.0%, high@0.5 **83.0%**,
random@0.5 77.0% — **inverted** at every ratio.

**Reading:** at 50% pruning on long chains the paper's ordering
(`low > high > random`) holds and half the tokens come off for free. At 80% it
breaks. On short chains it inverts entirely.

**Implication for this project:** GoT vertices are *short and dense* (a sorted
16-element list), not 25-step derivations. They sit on the side of that boundary
where entropy **failed**. This argues against building the coarsening operator
on entropy — a finding obtained cheaply, before committing to it.

---

## 5. Success criterion (unchanged since 2026-09-25)

> Reach **error 7.45 at 2,185 tokens** — the operating point Tree of Thoughts
> occupies. Graph of Thoughts currently sits at **8.28 error and 7,910 tokens**.

Measured, not aspirational.

---

## 6. Environment at a glance

| | |
|---|---|
| Dev machine | Windows 11, Git Bash + WSL2 |
| GPU server | `subhanu@10.208.67.120`, **no job scheduler**, 2× NVIDIA RTX A6000 48 GB |
| Access | SSH key at `~/.ssh/btp_server` (WSL side), driven via `wsl.exe` |
| Conda | `/home/subhanu/Time_series_Diffusion`, env `GOTComp-cu121`, Python 3.10 |
| Network | IITD proxy `10.10.78.61:3128`, needs periodic re-auth; frequently down |
| Disk | `/home` shared, has been 95–98% full |
| Models cached | Qwen2.5-7B-Instruct, DeepSeek-R1-Distill-Qwen-7B (15 GB), gpt2, TinyLlama |

See `TECHNICAL_ARCHITECTURE.md` §8 for operational detail.


---

## 7. November 2026 — work this overview originally missed

Added 2026-11-23 after inspecting the server and untracked files.

### CoarseGoT (`CoarseGoT.pdf`, untracked)

The project's defining document. Adds **exactly one** graph operation:

```
Contract(T_i, T_j)
```

- **GoT `Aggregate`** = combine complementary information
- **CoarseGoT `Contract`** = remove a redundant distinction

The reasoning LLM is **frozen**. The only learned component is a small scorer
`r̂_ij = f_φ(x_ij)` predicting the downstream task-loss increase from contracting
two current states, supervised by a paired intervention
`r_ij(G_t) = J_π(G_t^{i∼j}) − J_π(G_t)` with **the same seeds in both runs**.

Contraction is **adaptive, never a fixed ratio**: κ_q is an *output*. For a 4–5
state graph the expected behaviour is κ_q = 0, and if no pair passes, `M = I`
and the system is exactly GoT.

### E8A — native reasoning length (2026-11-20, 100 MATH-500 problems)

| Model | Effort | Acc | Reason tok (mean) | Steps (mean) | Time |
|---|---|---|---|---|---|
| gpt-oss-20b | low | 85/100 | 299 | 2.5 | 0.9 min |
| **gpt-oss-20b** | **medium** | **94/100** | 1,221 | 20.7 | 4.6 min |
| gpt-oss-20b | high | 90/100 | 4,997 | 78.5 | 15.8 min |
| R1-14B | native | 85/100 | 2,016 | 63.6 | 26.6 min |
| R1-7B | native | 88/100 | 2,979 | 96.9 | 17.9 min |

**medium beats high** — 94% vs 90% on 4× fewer reasoning tokens. More thinking
is actively worse here, which is directly on the compression thesis.

### BoN — accuracy vs inference cost (AIME24/25, HMMT25, gpt-oss-20b medium)

`accuracy / k-tokens per problem`:

| Method | aime2024 | aime2025 | hmmt2025 |
|---|---|---|---|
| Cons@n | 90.0 / 453.3 | 90.7 / 520.6 | 68.7 / 684.7 |
| Self-Certainty@n | 87.3 / 230.4 | 89.7 / 261.1 | 65.0 / 346.8 |
| **Think@n** | **89.7 / 227.3** | **91.0 / 257.2** | **66.3 / 338.9** |

**Think@n matches Cons@n accuracy at ~half the cost.** Replicates Fig. 5 of
arXiv:2602.13517. ⚠️ Whether Think@n is this project's contribution or the cited
paper's is **not determinable** from the recorded history — confirm before claiming it.

### Also new
- Official reference implementation located:
  `github.com/staymylove/COT_Compresstion_via_Step_entropy`
- `PLAN.md` rewritten (202 → 815 lines) as an operating plan for the next instance
- Commits `c5fa073` (protocol fix) and `02f77ca` (`--levels`, `--reuse-stage1`)
- Second conda env `/DATA/subhanu/environments/gptoss-vllm011` (vLLM 0.11.0)
