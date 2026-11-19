"""
Step-entropy pruning on GSM8K and MATH-500.
===========================================

Reproduces the static-pruning protocol of Li et al., "Making Slow Thinking
Faster: Compressing LLM Chain-of-Thought via Step Entropy" (ICLR 2026,
arXiv:2508.03346), on our own stack.

Protocol, per problem
---------------------
  1. Generate a full chain of thought, capturing per-token entropy.
  2. Segment on blank lines; compute length-normalised entropy per step.
  3. Select a fraction of steps to remove, by one of three strategies.
  4. Replace them with [SKIP] and ask the model for the final answer only.
  5. Score against ground truth.

Why all three strategies, always
--------------------------------
Running only ``low`` would be a mistake. "Removing 80% of steps barely
hurts accuracy" is not evidence that entropy identified the redundant
steps - it may simply mean the chain was decorative and *any* 80% could
go. The claim only has content if ``high`` and ``random`` degrade. So the
controls are not optional extras; they are what makes the result a result.

This is also our Axis-1 validation: if the criterion works on a chain, the
next question is whether it transfers to the vertices of a reasoning
graph, which is where our contribution lies.

Usage
-----
    # free pipeline check, no GPU
    python scripts/run_entropy_pruning.py --data data/math/smoke/gsm8k_20.csv \\
        --backend mock --limit 5

    # the real run
    python scripts/run_entropy_pruning.py --data data/math/gsm8k_test.csv \\
        --backend vllm --model-id Qwen/Qwen2.5-7B-Instruct \\
        --limit 200 --ratios 0.5 0.8 --out results/entropy_gsm8k
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from tqdm import tqdm

from got.backends import get_backend
from got.backends.local_models import DEFAULT_SYSTEM_PROMPT
from got.entropy import (
    apply_pruning,
    extract_thinking,
    measure_steps,
    pruning_report,
    select_to_prune,
)
from got.tasks.math_reasoning import (
    ANSWER_ONLY_PROMPT,
    COT_PROMPT,
    NO_THINKING_TEXT,
    OFFICIAL_COT_PROMPT,
    answers_match,
    build_compressed_prefill,
    extract_answer,
    states_answer,
)

STRATEGIES = ("low", "high", "random")
PROMPTS = {"official": OFFICIAL_COT_PROMPT, "legacy": COT_PROMPT}


def build_backend(args):
    common = {"temperature": args.temperature, "max_tokens": args.max_tokens}
    if args.backend == "mock":
        return get_backend("mock", seed=args.seed, **common)
    if not args.model_id:
        sys.exit(f"--model-id is required for --backend {args.backend}")
    return get_backend(
        args.backend, model_id=args.model_id,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.n_ctx,
        gpu_memory_utilization=args.gpu_memory_utilization,
        system_prompt=None if args.system_prompt == "none" else DEFAULT_SYSTEM_PROMPT,
        top_p=args.top_p,
        **common,
    )


def measure_both(body: str, out: Dict[str, Any], rank_by: str):
    """Steps scored under both entropy definitions; ``.entropy`` is the ranking one.

    ``H_dist_bits``     top-k distribution entropy (approximates the paper's Eq.)
    ``H_sampled_nats``  -p ln p of the sampled token (the official code)
    Both use the same token-to-step alignment, so step i is the same text.
    """
    texts = out.get("token_texts")
    steps = measure_steps(body, out["token_entropies"], texts)
    raw = out.get("token_sampled_neg_plogp")
    alt = (measure_steps(body, [x if x is not None else 0.0 for x in raw], texts)
           if raw is not None else None)
    for i, s in enumerate(steps):
        s.extra["H_dist_bits"] = s.entropy
        s.extra["H_sampled_nats"] = alt[i].entropy if alt else None
        if rank_by == "sampled" and alt:
            s.entropy = alt[i].entropy
    return steps


def load_stage1(path: str, rows: List[Dict[str, Any]], args) -> List[Dict[str, Any]]:
    """Rebuild stage-1 chains from an earlier run's records instead of sampling.

    Lets two stage-3 variants (e.g. free vs cue) prune the *same* chains, so
    any difference between them is the variant, not resampling noise. The
    answer, truncation and answer-in-think flags are recomputed with the
    current code; step texts and entropies are taken as recorded.
    """
    from got.entropy import StepMeasurement

    src_summary = path.replace("_records.jsonl", "_summary.json")
    if os.path.exists(src_summary):
        cfg = json.load(open(src_summary, encoding="utf-8")).get("config", {})
        for key in ("model_id", "prompt", "logprobs"):
            if key in cfg and cfg[key] != getattr(args, key):
                sys.exit(f"--reuse-stage1: {key} differs from the source run "
                         f"({cfg[key]!r} vs {getattr(args, key)!r})")
    full = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("stage") == "full":
            full[str(r["id"])] = r
    key = "H_dist_bits" if args.entropy == "dist" else "H_sampled_nats"
    chains = []
    for row in rows:
        r = full.get(str(row.get("id")))
        if r is None:
            sys.exit(f"--reuse-stage1: problem id {row.get('id')} not in {path}")
        steps = []
        for s in r["steps"]:
            h = s.get(key)
            if h is None:
                sys.exit(f"--reuse-stage1: step score {key} missing in {path}")
            st = StepMeasurement(index=s["i"], text=s["text"], n_tokens=s["n_tokens"],
                                 entropy=h, total_entropy=h * s["n_tokens"])
            st.extra.update({"H_dist_bits": s.get("H_dist_bits"),
                             "H_sampled_nats": s.get("H_sampled_nats")})
            steps.append(st)
        text = r["raw_text"]
        ans = extract_answer(text)
        chains.append({
            "id": r["id"], "question": r["question"], "truth": r["truth"],
            "text": text, "steps": steps, "n_tokens": r["n_tokens"],
            "full_answer": ans,
            "truncated": (r.get("finish_reason") == "length" or "</think>" not in text),
            "answer_steps": [s.index for s in steps if states_answer(s.text, ans)],
            "_record": r,
        })
    return chains


def is_truncated(out: Dict[str, Any]) -> bool:
    """Hit the token budget, or never closed the think block."""
    return out.get("finish_reason") == "length" or "</think>" not in out["text"]


def _git(*cmd: str) -> str:
    try:
        return subprocess.run(["git", "-C", REPO, *cmd], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def run_metadata(args, lm) -> Dict[str, Any]:
    """Everything needed to reproduce or audit this run, minus the outputs."""
    meta: Dict[str, Any] = {
        "command": " ".join([sys.executable] + sys.argv),
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "git_commit": _git("rev-parse", "HEAD") or None,
        # Uncommitted changes mean the commit alone does not reproduce the run.
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "entropy": {
            "top_k": args.logprobs,
            "renormalised_over_top_k": True,
            "log_base": 2,
            "length_normalised": True,
            "note": "top-k renormalised entropy is a lower bound on full-vocabulary "
                    "entropy; use for within-chain ranking only",
            "steps_from": "text before the first </think> (see got.entropy.extract_thinking)",
        },
        "system_prompt": None if args.system_prompt == "none" else DEFAULT_SYSTEM_PROMPT,
        "latency_note": "batch wall-clock; per-instance latency is not separable "
                        "under batched generation",
    }
    build = getattr(lm, "_build_prompt", None)
    if callable(build):
        try:
            ex = PROMPTS[args.prompt].format(question="<QUESTION>")
            meta["rendered_stage1_example"] = build(ex, "")
            meta["rendered_stage3_example"] = build(
                ex, build_compressed_prefill(
                    "<STEP>\n\n[SKIP]", think_tags=args.think_tags,
                    answer_cue="" if args.stage3 == "free" else "Final answer:"))
        except Exception as exc:  # mock backends render differently
            meta["rendered_example_error"] = repr(exc)
    return meta


def _r(x):
    return None if x is None else round(x, 6)


def steps_to_json(steps) -> List[Dict[str, Any]]:
    return [{"i": s.index, "n_tokens": s.n_tokens, "entropy_ranked": _r(s.entropy),
             "H_dist_bits": _r(s.extra.get("H_dist_bits")),
             "H_sampled_nats": _r(s.extra.get("H_sampled_nats")),
             "text": s.text} for s in steps]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Step-entropy CoT pruning on GSM8K / MATH-500",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", required=True, help="CSV from download_math_data.py")
    ap.add_argument("--limit", type=int, default=50, help="problems (0 = all)")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.8],
                    help="prune fractions to evaluate")
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES),
                    choices=STRATEGIES)
    ap.add_argument("--out", default="results/entropy")
    ap.add_argument("--backend", default="mock", choices=["mock", "vllm"])
    ap.add_argument("--model-id")
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    # Defaults follow the official implementation where our budget allows:
    # temp 0.6 / top_p 0.95 (theirs), 16k thinking tokens (theirs: 32768).
    ap.add_argument("--n-ctx", type=int, default=20480)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=16384,
                    help="stage-1 budget (full chain)")
    ap.add_argument("--answer-max-tokens", type=int, default=4096,
                    help="stage-3 budget for the answer after the pruned chain")
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default="official",
                    help="'official' = the paper code's prompt; 'legacy' = our "
                         "pre-2026-11-19 formatting prompt")
    ap.add_argument("--stage3", choices=["free", "cue"], default="free",
                    help="'free' = close </think> and let the model answer "
                         "(official); 'cue' = force a 'Final answer:' line")
    ap.add_argument("--entropy", choices=["dist", "sampled"], default="dist",
                    help="ranking score: 'dist' = top-k distribution entropy "
                         "(paper Eq.); 'sampled' = -p ln p of the sampled token "
                         "(official code). Both are always logged.")
    ap.add_argument("--levels", nargs="+", default=None,
                    help="keep only rows whose 'level' column is one of these "
                         "(MATH-500: 1-5); applied before --limit")
    ap.add_argument("--reuse-stage1", default=None, metavar="RECORDS_JSONL",
                    help="take stage-1 chains from an earlier run's "
                         "*_records.jsonl instead of generating them")
    ap.add_argument("--logprobs", type=int, default=20,
                    help="top-k for the entropy estimate; higher is tighter")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=32)
    # Reasoning models (DeepSeek-R1) emit <think>...</think>; instruct models
    # (Qwen2.5) never do, and wrapping their prefill in tags they have never
    # seen is its own distribution shift. Default on, since the paper's models
    # are reasoning models.
    ap.add_argument("--think-tags", dest="think_tags", action="store_true",
                    default=True, help="wrap the pruned chain in <think> tags")
    ap.add_argument("--no-think-tags", dest="think_tags", action="store_false",
                    help="prefill the chain without think tags (instruct models)")
    # DeepSeek advises no system prompt for the R1 distills, and the default
    # GoT one says "Do not add explanations" - the opposite of what this
    # experiment measures. Runs before 2026-11-19 used "default".
    ap.add_argument("--system-prompt", choices=["none", "default"], default="none",
                    help="vLLM only: 'none' omits the system turn; 'default' uses "
                         "the GoT system prompt")
    args = ap.parse_args()

    with open(args.data, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if args.levels:
        if rows and "level" not in rows[0]:
            sys.exit(f"--levels: {args.data} has no 'level' column")
        rows = [r for r in rows if str(r.get("level")) in set(args.levels)]
    if args.limit:
        rows = rows[: args.limit]

    tag = os.path.splitext(os.path.basename(args.data))[0]
    os.makedirs(args.out, exist_ok=True)
    print(f"Dataset   : {args.data}  ({len(rows)} problems)")
    print(f"Backend   : {args.backend}  {args.model_id or ''}")
    print(f"Ratios    : {args.ratios}   Strategies: {args.strategies}")
    print(f"Prompt    : {args.prompt}   stage 3: {args.stage3}   rank by: {args.entropy}\n")
    cot = PROMPTS[args.prompt]
    cue = "" if args.stage3 == "free" else "Final answer:"
    answer_budget = args.answer_max_tokens if args.stage3 == "free" else 256

    lm = build_backend(args)
    meta = run_metadata(args, lm)

    # Full per-instance record of every model call - raw output, steps with
    # their entropies, pruned indices, prefill, latency - one JSON object per
    # line, flushed per batch so an interrupted run keeps what it produced.
    rp = os.path.join(args.out, f"{tag}_records.jsonl")
    rec_fh = open(rp, "w", encoding="utf-8")

    def record(obj: Dict[str, Any]) -> None:
        rec_fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    # ---------------- Stage 1: full chains, with entropy ----------------
    chains: List[Dict[str, Any]] = []
    t0 = time.time()
    if args.reuse_stage1:
        print(f"Stage 1/3  reusing chains from {args.reuse_stage1}")
        chains = load_stage1(args.reuse_stage1, rows, args)
        for c in chains:
            r = dict(c.pop("_record"))
            r.update({"reused_from": args.reuse_stage1, "answer": c["full_answer"],
                      "correct": int(answers_match(c["full_answer"], c["truth"])),
                      "truncated": c["truncated"], "answer_steps": c["answer_steps"]})
            record(r)
        rec_fh.flush()
    else:
        print("Stage 1/3  generating full chains with token entropy")
        for i in tqdm(range(0, len(rows), args.batch), unit="batch"):
            chunk = rows[i: i + args.batch]
            prompts = [cot.format(question=r["question"]) for r in chunk]
            tb = time.time()
            outs = lm.generate_with_entropy(
                prompts, max_tokens=args.max_tokens, logprobs=args.logprobs)
            lat = round(time.time() - tb, 3)
            for r, o in zip(chunk, outs):
                body = extract_thinking(o["text"])
                steps = measure_both(body, o, args.entropy)
                ans = extract_answer(o["text"])
                trunc = is_truncated(o)
                # Steps inside the think block that already state the answer.
                ans_steps = [s.index for s in steps if states_answer(s.text, ans)]
                chains.append({
                    "id": r.get("id"), "question": r["question"], "truth": r["answer"],
                    "text": o["text"], "steps": steps, "n_tokens": o.get("n_tokens", 0),
                    "full_answer": ans, "truncated": trunc, "answer_steps": ans_steps,
                })
                record({
                    "stage": "full", "id": r.get("id"), "question": r["question"],
                    "truth": r["answer"], "raw_text": o["text"], "thinking": body,
                    "n_tokens": o.get("n_tokens", 0),
                    "finish_reason": o.get("finish_reason"), "truncated": trunc,
                    "answer_steps": ans_steps,
                    "steps": steps_to_json(steps),
                    "answer": ans, "correct": int(answers_match(ans, r["answer"])),
                    "batch_latency_s": lat, "batch_size": len(chunk),
                })
            rec_fh.flush()
    gen_s = time.time() - t0

    # Per-instance rows for EVERY stage, not just the pruned ones. The
    # baseline has to be re-gradable too: a scorer fix that lifts the pruned
    # cells but leaves the full chain at its old grading inflates every
    # margin measured against it.
    per_instance: List[Dict[str, Any]] = []
    for c in chains:
        hit = answers_match(c["full_answer"], c["truth"])
        per_instance.append({
            "id": c["id"], "ratio": "-", "strategy": "full",
            "correct": int(hit), "answer": c["full_answer"], "truth": c["truth"],
            "n_steps": len(c["steps"]), "n_pruned": 0,
            "tokens_before": c["n_tokens"], "tokens_after": c["n_tokens"],
            "mean_entropy_kept": round(
                sum(s.entropy for s in c["steps"]) / len(c["steps"]), 4
            ) if c["steps"] else 0.0,
            "mean_entropy_pruned": 0.0,
            "truncated": int(c["truncated"]),
            "answer_in_think": int(bool(c["answer_steps"])),
            "answer_step_kept": "-",
        })

    # Truncated chains (budget hit, or no </think>) are KEPT in every
    # accuracy - the official code silently drops them, which only counts
    # the chains that finished - and also reported separately.
    trunc_ids = {c["id"] for c in chains if c["truncated"]}
    n_complete = len(chains) - len(trunc_ids)
    base_correct = sum(r["correct"] for r in per_instance if r["strategy"] == "full")
    base_correct_complete = sum(r["correct"] for r in per_instance
                                if r["strategy"] == "full" and not r["truncated"])
    base_tokens = sum(c["n_tokens"] for c in chains) / max(1, len(chains))
    mean_steps = sum(len(c["steps"]) for c in chains) / max(1, len(chains))
    print(f"\n  full chain: acc {base_correct/len(chains):.1%}  "
          f"mean tokens {base_tokens:.0f}  mean steps {mean_steps:.1f}  "
          f"({gen_s:.0f}s)")
    print(f"  truncated chains: {len(trunc_ids)}/{len(chains)} "
          f"(kept in all accuracies; complete-only figures also reported)")

    if mean_steps < 2:
        print("\n  !! WARNING: chains average fewer than 2 steps, so there is")
        print("     nothing to prune. The model is not emitting blank-line")
        print("     separated steps - check the prompt before trusting results.")

    # ---------------- Stage 2: no-reasoning control ----------------
    # Reasoning models: same prompt as stage 1, with the think block closed
    # for the model ("NoThinking"), then a free answer under the stage-3
    # budget. Asking an R1 model for "no reasoning" with a 96-token cap only
    # measured truncation (0/4 on 2026-11-19). Instruct models (no think
    # tags) keep the old answer-only prompt.
    nothink = args.think_tags
    print("\nStage 2/3  no-reasoning control (the floor to beat): "
          + ("closed think block" if nothink else "answer-only prompt"))
    ctrl_correct = 0
    for i in tqdm(range(0, len(rows), args.batch), unit="batch"):
        chunk = rows[i: i + args.batch]
        if nothink:
            ctrl_prompts = [cot.format(question=r["question"]) for r in chunk]
            # Same stage-3 mode as the pruned cells (free, or forced cue), so
            # the floor is measured under the same answering conditions.
            ctrl_pre = build_compressed_prefill(NO_THINKING_TEXT, think_tags=True,
                                                answer_cue=cue)
            ctrl_prefills = [ctrl_pre] * len(chunk)
            ctrl_budget = answer_budget
        else:
            ctrl_prompts = [ANSWER_ONLY_PROMPT.format(question=r["question"]) for r in chunk]
            ctrl_prefills, ctrl_budget = None, 96
        tb = time.time()
        outs = lm.generate_with_entropy(ctrl_prompts, max_tokens=ctrl_budget,
                                        logprobs=1, prefills=ctrl_prefills)
        lat = round(time.time() - tb, 3)
        for r, o in zip(chunk, outs):
            ans = extract_answer(o["text"])
            hit = answers_match(ans, r["answer"])
            ctrl_correct += hit
            record({
                "stage": "none", "id": r.get("id"), "truth": r["answer"],
                "mode": "nothinking_prefill" if nothink else "answer_only_prompt",
                "prefill": ctrl_prefills[0] if ctrl_prefills else None,
                "raw_text": o["text"], "answer": ans, "correct": int(hit),
                "finish_reason": o.get("finish_reason"),
                "answer_tokens": o.get("n_tokens", 0),
                "batch_latency_s": lat, "batch_size": len(chunk),
            })
            per_instance.append({
                "id": r.get("id"), "ratio": "-", "strategy": "none",
                "correct": int(hit), "answer": ans, "truth": r["answer"],
                "n_steps": 0, "n_pruned": 0,
                "tokens_before": 0, "tokens_after": 0,
                "mean_entropy_kept": 0.0, "mean_entropy_pruned": 0.0,
                "truncated": int(r.get("id") in trunc_ids),
                "answer_in_think": "-", "answer_step_kept": "-",
            })
    print(f"\n  no-reasoning control: acc {ctrl_correct/len(rows):.1%}")

    # Chains whose think block already states the answer, and those that do not.
    ait_ids = {c["id"] for c in chains if c["answer_steps"]}
    n_clean = len(chains) - len(ait_ids)
    base_correct_clean = sum(r["correct"] for r in per_instance
                             if r["strategy"] == "full" and r["id"] not in ait_ids)
    print(f"  chains stating the answer inside <think>: {len(ait_ids)}/{len(chains)}")

    # ---------------- Stage 3: prune and re-answer ----------------
    print("\nStage 3/3  pruning and re-answering")
    results: List[Dict[str, Any]] = []
    for ratio in args.ratios:
        for strat in args.strategies:
            correct, correct_complete, tok_before, tok_after = 0, 0, 0, 0
            correct_clean, ans_kept = 0, 0
            for i in tqdm(range(0, len(chains), args.batch),
                          desc=f"  {strat:<6} r={ratio}", unit="batch"):
                chunk = chains[i: i + args.batch]
                prompts, prefills, reports, pidx = [], [], [], []
                for c in chunk:
                    idx = select_to_prune(c["steps"], ratio, strat, args.seed)
                    pidx.append(idx)
                    pruned = apply_pruning(c["steps"], idx)
                    reports.append(pruning_report(c["steps"], idx))
                    # The question goes in the user turn; the pruned chain is
                    # pre-filled into the ASSISTANT turn, so the model resumes
                    # its own reasoning rather than reading someone else's.
                    prompts.append(cot.format(question=c["question"]))
                    prefills.append(build_compressed_prefill(
                        pruned, think_tags=args.think_tags, answer_cue=cue))
                tb = time.time()
                outs = lm.generate_with_entropy(
                    prompts, max_tokens=answer_budget, logprobs=1, prefills=prefills)
                lat = round(time.time() - tb, 3)
                for c, o, rep, idx, pre in zip(chunk, outs, reports, pidx, prefills):
                    ans = extract_answer(o["text"])
                    hit = answers_match(ans, c["truth"])
                    correct += hit
                    correct_complete += hit and not c["truncated"]
                    correct_clean += hit and not c["answer_steps"]
                    kept = [j for j in c["answer_steps"] if j not in set(idx)]
                    ans_kept += bool(kept)
                    record({
                        "stage": "pruned", "id": c["id"], "ratio": ratio,
                        "strategy": strat, "pruned_idx": idx, "prefill": pre,
                        "answer_steps": c["answer_steps"], "answer_steps_kept": kept,
                        "raw_text": o["text"], "answer": ans, "correct": int(hit),
                        "truth": c["truth"], "report": rep,
                        "chain_truncated": c["truncated"],
                        "finish_reason": o.get("finish_reason"),
                        "answer_tokens": o.get("n_tokens", 0),
                        "batch_latency_s": lat, "batch_size": len(chunk),
                    })
                    tok_before += rep["tokens_before"]
                    tok_after += rep["tokens_after"]
                    per_instance.append({
                        "id": c["id"], "ratio": ratio, "strategy": strat,
                        "correct": int(hit), "answer": ans, "truth": c["truth"],
                        "n_steps": rep["n_steps"], "n_pruned": rep["n_pruned"],
                        "tokens_before": rep["tokens_before"],
                        "tokens_after": rep["tokens_after"],
                        "mean_entropy_kept": round(rep["mean_entropy_kept"], 4),
                        "mean_entropy_pruned": round(rep["mean_entropy_pruned"], 4),
                        "truncated": int(c["truncated"]),
                        "answer_in_think": int(bool(c["answer_steps"])),
                        "answer_step_kept": int(bool(kept)) if c["answer_steps"] else "-",
                    })
            rec_fh.flush()
            results.append({
                "ratio": ratio, "strategy": strat,
                "accuracy": correct / len(chains),
                "correct": correct,
                "accuracy_complete_chains": (correct_complete / n_complete
                                             if n_complete else None),
                # Chains with no answer statement inside <think>: nothing to leak.
                "accuracy_no_answer_in_think": (correct_clean / n_clean
                                                if n_clean else None),
                "answer_step_kept": ans_kept,
                "token_reduction": 1 - tok_after / max(1, tok_before),
            })

    # ---------------- Report ----------------
    print(f"\n{'strategy':<9} {'ratio':>6} {'accuracy':>9} {'vs full':>9} {'tok saved':>10}")
    print("-" * 48)
    base_acc = base_correct / len(chains)
    print(f"{'full':<9} {'-':>6} {base_acc:9.1%} {'-':>9} {'-':>10}")
    print(f"{'none':<9} {'-':>6} {ctrl_correct/len(rows):9.1%} "
          f"{ctrl_correct/len(rows)-base_acc:+9.1%} {'100%':>10}")
    for r in results:
        print(f"{r['strategy']:<9} {r['ratio']:6.2f} {r['accuracy']:9.1%} "
              f"{r['accuracy']-base_acc:+9.1%} {r['token_reduction']:10.1%}")
    if trunc_ids and n_complete:
        print(f"\ncomplete chains only (n={n_complete}): full "
              f"{base_correct_complete/n_complete:.1%}  " + "  ".join(
                  f"{r['strategy']}@{r['ratio']} {r['accuracy_complete_chains']:.1%}"
                  for r in results))
    if ait_ids:
        print(f"\nanswer stated inside <think> in {len(ait_ids)}/{len(chains)} chains; "
              f"answer step survived pruning in: " + "  ".join(
                  f"{r['strategy']}@{r['ratio']} {r['answer_step_kept']}/{len(ait_ids)}"
                  for r in results))
        if n_clean:
            print(f"without those chains (n={n_clean}): full "
                  f"{base_correct_clean/n_clean:.1%}  " + "  ".join(
                      f"{r['strategy']}@{r['ratio']} {r['accuracy_no_answer_in_think']:.1%}"
                      for r in results))

    rec_fh.close()
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    summary = {
        "config": vars(args),
        "meta": meta,
        "baseline": {"accuracy": base_acc, "correct": base_correct, "n": len(chains),
                     "mean_tokens": base_tokens, "mean_steps": mean_steps,
                     "n_truncated": len(trunc_ids),
                     "n_answer_in_think": len(ait_ids),
                     "accuracy_no_answer_in_think": (base_correct_clean / n_clean
                                                     if n_clean else None),
                     "accuracy_complete_chains": (base_correct_complete / n_complete
                                                  if n_complete else None)},
        "answer_only": {"accuracy": ctrl_correct / len(rows)},
        "pruned": results,
    }
    jp = os.path.join(args.out, f"{tag}_summary.json")
    cp = os.path.join(args.out, f"{tag}_instances.csv")
    with open(jp, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    if per_instance:
        with open(cp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per_instance[0].keys()))
            w.writeheader(); w.writerows(per_instance)

    # The claim only holds if the controls degrade. Say so explicitly.
    low = [r for r in results if r["strategy"] == "low"]
    others = [r for r in results if r["strategy"] in ("high", "random")]
    if low and others:
        best_low = max(r["accuracy"] for r in low)
        best_other = max(r["accuracy"] for r in others)
        print()
        if best_low > best_other + 0.02:
            print(f"Entropy criterion HOLDS: low-entropy pruning beats the controls "
                  f"by {best_low - best_other:+.1%}.")
        else:
            print(f"Entropy criterion NOT supported here: low-entropy pruning is "
                  f"{best_low - best_other:+.1%} against the controls. Either the "
                  f"chains carry little redundancy, or segmentation is wrong.")

    print(f"\nSummary  : {jp}\nPer-item : {cp}\nRecords  : {rp}")


if __name__ == "__main__":
    main()
