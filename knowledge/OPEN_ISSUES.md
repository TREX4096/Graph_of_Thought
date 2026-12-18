# OPEN_ISSUES

> As of 2026-11-23, repo HEAD `02f77ca`. Ordered by severity.

---

## 1. 🔴 SECURITY — leaked credentials were never rotated

The repository `github.com/TREX4096/Graph_of_Thought` is **public**. `cd.sh` was
tracked and contained the SSH password and the IITD proxy password across ≥3
commits (through `42d827d`, sanitised in `2642daf` on 2026-09-25).

**Verified by hash on 2026-10-17: both were still the leaked values.** Not
re-checked since.

- They remain in git history (`git show 42d827d:cd.sh`) and in every clone.
- The server is reachable at the address in those commits.
- `.env` / `.env.example` are correctly gitignored now, but `.env` still holds
  the same values.

**Action:** `passwd` on the server; rotate the proxy credential; consider
`gh repo edit --visibility private`. History rewriting is cleanup, *not*
remediation — rotation is the only fix.

---

## 2. 🔴 The CoarseGoT method is specified but E0–E7 have not run

`CoarseGoT.pdf` (20 pages, Nov 2026) fully specifies the contribution:
`Contract(Ti, Tj)`, a learned pairwise scorer `r̂ij = f_φ(x_ij)` predicting
downstream loss, paired-intervention supervision, adaptive (not fixed-ratio)
behaviour, and experiments E0–E8.

**What has run:** E8A only (native reasoning length), plus the separate BoN
study. No `results/` directory exists for E0–E7.

The handbook's own execution order (§24) starts: *fix graph logging and pass E0*
→ implement contraction → paired-risk labels → train scorer → E1/E2. **None of
steps 1–11 is evidenced in the repository.**

Required code changes listed in §6 (graph node schema, log every graph
checkpoint, candidate-pair filter, implement contraction) — **status unverified;
no `Contract` operation exists in `got/operations.py`.**

---

## 3. 🟠 R2–R5 of the GoT matrix never completed

The matrix died 2026-09-25 after R1. Outstanding: difficulty sweep (32, 128),
set intersection all schemes, aggregation-attempt sweep (k = 3, 5, 10),
chunk-count sweep (m = 2, 4, 8), refinement ablation.

R4 and R5 matter most — they show *where inside the graph* cost converts to
quality, which is what a contraction policy needs. Scripted and ready
(`scripts/run_tmux.sh`), just never rerun.

---

## 4. 🟠 Commit `c5fa073` is not reflected in these knowledge files

*"Fix step-entropy protocol: think-tag leak, official prompt, scorer, logging"*
(2026-11-19). Made after locating the official reference implementation
`github.com/staymylove/COT_Compresstion_via_Step_entropy`.

This likely **supersedes** parts of D-17 (stage-3 prefill) and D-18 (scorer) in
`DECISION_LOG.md`. All entropy numbers in these files predate it.

**Action:** `git show c5fa073` and reconcile before quoting any entropy result.

---

## 5. 🟠 The deck reports superseded numbers

`docs/Graph_of_Thoughts_BTP.pptx` (18 slides) was last regenerated 2026-09-26
and shows:
- MATH-500 figures from before the scorer and baseline-logging fixes
- a vertex-compression claim of 3.8× (measured, correct)
- **nothing** about gpt-oss-20b, E8A, BoN, Think@n, or CoarseGoT

`BTP_Final_Presentation.pdf` (Nov 19) and `endterm_report_final.pdf` (Nov 19)
are newer and untracked — **their relationship to the pptx is unknown.**

Regenerate with `node docs/make_deck.js docs/Graph_of_Thoughts_BTP.pptx`.

---

## 6. 🟡 Untracked work not in version control

```
BTP_Final_Presentation.pdf   CoarseGoT.pdf   endterm_report_final.pdf
report/main.tex  report/IITD-_logo.png
scripts/bon_generate.py  scripts/bon_prefix_scores.py
scripts/bon_aggregate.py  scripts/download_bon_data.py
knowledge/
```

`CoarseGoT.pdf` is the project's defining document and is **not committed**.
`PLAN.md` is modified (202 → 815 lines) and uncommitted.

---

## 7. 🟡 The orthogonality assumption is untested

The whole cost argument rests on `cost ≈ |V| × tokens-per-vertex` with the two
factors independent, so savings multiply. **Never tested.** Compressing vertex
content could change which vertices matter.

---

## 8. 🟡 Entropy as a vertex criterion — hypothesis only

Evidence says entropy works on long chains and inverts on short ones, and GoT
vertices are short. But **entropy has never been computed on an actual GoT
vertex**. The inference is reasonable and unverified.

CoarseGoT §4.2 now proposes a richer feature vector
`x_ij = [e_i, e_j, |e_i−e_j|, e_i⊙e_j, cos(e_i,e_j), H_i, H_j, d_i, d_j,
same-parent, operation types, …]` in which entropy is one feature among many —
which may make the question moot.

---

## 9. 🟡 Statistical significance — partly addressed

**Corrected:** the hard-MATH-500 ablation *does* carry a significance test —
McNemar **p = 0.0009** on 101 leak-free chains (low@0.8 22 vs high@0.8 39).

Still missing elsewhere: the GoT matrix, E8A and BoN are single runs at
temperature 1.0 with n = 90–100 and no seeds or error bars. E8A's 94 vs 90 is
4 problems out of 100.

CoarseGoT §20.2 requires *problem-level uncertainty* in reported results. Not
currently done.

---

## 10. 🟡 Two different server addresses are on record

- Used throughout *this* session and reachable: **`subhanu@10.208.67.120`**
- Stated in both `PLAN.md` and `HANDOFF_20261120.md`: **`subhanu@10.208.67.23`**

Two independent documents give `.23`, so treat that as canonical and `.120` as
possibly a second interface or a stale alias. Confirm before relying on either.

---

## 11. 🟡 Infrastructure fragility

- **Disk:** `/home` has been 95–98% full on a shared 1.6 TB volume.
- **Proxy:** drops frequently; HTTP 302 on CONNECT. Workaround: git bundle over SSH.
- **Two conda envs now in play:** `GOTComp-cu121` (vLLM 0.7.3, the GoT work) and
  `/DATA/subhanu/environments/gptoss-vllm011` (vLLM 0.11.0, the gpt-oss work).
  **Do not mix them** — the E8A/BoN scripts need the latter.
- **Shared GPUs:** always `nvidia-smi` first; set `CUDA_VISIBLE_DEVICES` and lower
  `--gpu-memory-utilization`.
- **No job scheduler.** Use tmux or `run_direct.sh --bg`.

---

## 12. 🟢 Smaller known limitations

- `keyword_counting` / `document_merging`: data only, no GoO builders.
- `run_benchmark.py --task` accepts only `sorting` and `set_intersection`.
- Document merging cannot be auto-graded (needs an LLM judge).
- Top-k entropy is a **lower bound** — fine for ranking, not for absolute values.
- `build_compressed_prompt` is deprecated; use `build_compressed_prefill`.
- The deck has **never been visually inspected** — no LibreOffice on either
  machine; QA was schema + geometry only.
- Montserrat is not bundled with Office; the deck reflows unless installed/embedded.
- ToT's measured latency is a **floor**, not a constant (rejected rewrites are
  not on the answer's path).
- Whether **Think@n** is this project's contribution or the cited paper's
  (arXiv:2602.13517) is not determinable from the recorded history.
