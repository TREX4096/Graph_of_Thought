"""
E8A - native reasoning length across models and reasoning efforts.
==================================================================

CoarseGoT handbook, experiment E8A: run each model on the same fixed problem
sample with the same prompt, answer extraction and generation cap, and record
how much it reasons. The question it answers for the project: does a model
(or a higher reasoning effort) produce more reasoning - more tokens and more
reasoning steps - than DeepSeek-R1 / Qwen, and so more raw material for graph
coarsening?

What is measured per problem
----------------------------
* reasoning_tokens / answer_tokens, counted on generated token ids:
    - think-tag models (DeepSeek-R1 distills, Qwen3 thinking): reasoning is
      everything before </think>; the template pre-opens <think>.
    - GPT-OSS (harmony format): reasoning is the "analysis" channel, the answer
      the "final" channel. Special tokens are kept in the decoded text so the
      channels can be split.
* reasoning_steps: blank-line segments of the reasoning text (got.entropy).
  This is the step / "node" count used throughout the project; it is a
  secondary measure (handbook section 18.2) - tokens are primary.
* truncated (hit the cap, or never left the reasoning section), accuracy,
  batch latency.

Only token counts and step counts are reported; the semantic content of the
reasoning is not scored.

Usage
-----
    python scripts/e8a_native_length.py --model-id openai/gpt-oss-20b \\
        --family gpt-oss --effort high --out results/e8a/gpt_oss_20b_high
    python scripts/e8a_native_length.py --model-id deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \\
        --family think --out results/e8a/r1_7b

The sample (default: 100 MATH-500 problems, seed 42) is written to
<out>/sample_ids.json so every run can be checked to use the same problems.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics as st
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from got.entropy import segment_steps                      # noqa: E402
from got.tasks.math_reasoning import (                     # noqa: E402
    OFFICIAL_COT_PROMPT, answers_match, extract_answer)

THINK_CLOSE = "</think>"
HARMONY_FINAL = "<|channel|>final<|message|>"
HARMONY_ANALYSIS = "<|channel|>analysis<|message|>"
HARMONY_END_TOKENS = ("<|return|>", "<|end|>", "<|call|>")


def load_sample(path: str, n: int, seed: int):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    idx = sorted(random.Random(seed).sample(range(len(rows)), n)) if n and n < len(rows) else range(len(rows))
    return [rows[i] for i in idx]


def render(tok, question: str, family: str, effort: str | None) -> str:
    msgs = [{"role": "user", "content": OFFICIAL_COT_PROMPT.format(question=question)}]
    kw = {"reasoning_effort": effort} if family == "gpt-oss" else {}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def split_output(tok, token_ids, text: str, family: str):
    """Return (reasoning_text, answer_text, n_reasoning_tokens, n_answer_tokens, left_reasoning)."""
    ids = list(token_ids)
    if family == "gpt-oss":
        if HARMONY_FINAL not in text:
            body = text.split(HARMONY_ANALYSIS, 1)[-1]
            return _strip_harmony(body), "", len(ids), 0, False
        reasoning_text, answer_text = text.split(HARMONY_FINAL, 1)
        reasoning_text = _strip_harmony(reasoning_text.split(HARMONY_ANALYSIS, 1)[-1])
        answer_text = _strip_harmony(answer_text)
        # Exact token split: the answer starts after the "final" channel header.
        hdr = tok.encode(HARMONY_FINAL, add_special_tokens=False)
        pos = _find_subseq(ids, hdr)
        if pos < 0:   # header tokenised differently: fall back to re-encoding the answer
            n_ans = len(tok.encode(answer_text, add_special_tokens=False))
            return reasoning_text, answer_text, max(0, len(ids) - n_ans), n_ans, True
        n_reason = pos + len(hdr)
        return reasoning_text, answer_text, n_reason, len(ids) - n_reason, True
    # think-tag models: count tokens up to and including the </think> token
    close_ids = tok.encode(THINK_CLOSE, add_special_tokens=False)
    pos = _find_subseq(ids, close_ids)
    if pos < 0:
        return text.replace("<think>", "").strip(), "", len(ids), 0, False
    n_reason = pos + len(close_ids)
    reasoning_text, answer_text = text.split(THINK_CLOSE, 1) if THINK_CLOSE in text else (text, "")
    return reasoning_text.replace("<think>", "").strip(), answer_text.strip(), n_reason, len(ids) - n_reason, True


def _strip_harmony(s: str) -> str:
    for t in HARMONY_END_TOKENS + ("<|start|>assistant",):
        s = s.replace(t, "")
    return s.strip()


def _find_subseq(seq, sub):
    if not sub:
        return -1
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


def _git(*cmd):
    try:
        return subprocess.run(["git", "-C", REPO, *cmd], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def main() -> None:
    ap = argparse.ArgumentParser(description="E8A native reasoning length",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--family", required=True, choices=["gpt-oss", "think"])
    ap.add_argument("--effort", choices=["low", "medium", "high"], default=None,
                    help="GPT-OSS reasoning effort (required for --family gpt-oss)")
    ap.add_argument("--data", default="data/math/math500_test.csv")
    ap.add_argument("--n", type=int, default=100, help="sample size (0 = all)")
    ap.add_argument("--seed", type=int, default=42, help="sample seed")
    ap.add_argument("--max-tokens", type=int, default=32768, help="generation cap (same for every model)")
    ap.add_argument("--max-model-len", type=int, default=34816)
    ap.add_argument("--temperature", type=float, default=None,
                    help="default: model's recommended (gpt-oss 1.0, think 0.6)")
    ap.add_argument("--top-p", type=float, default=None,
                    help="default: model's recommended (gpt-oss 1.0, think 0.95)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--cpu-offload-gb", type=float, default=0.0)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--sampling-seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.family == "gpt-oss" and not args.effort:
        sys.exit("--effort is required for GPT-OSS")
    temp = args.temperature if args.temperature is not None else (1.0 if args.family == "gpt-oss" else 0.6)
    top_p = args.top_p if args.top_p is not None else (1.0 if args.family == "gpt-oss" else 0.95)

    os.chdir(REPO)
    os.makedirs(args.out, exist_ok=True)
    rows = load_sample(args.data, args.n, args.seed)
    ids = [r["id"] for r in rows]
    json.dump({"data": args.data, "n": len(ids), "seed": args.seed, "ids": ids},
              open(os.path.join(args.out, "sample_ids.json"), "w"), indent=1)

    from vllm import LLM, SamplingParams
    import vllm
    llm_kw = dict(model=args.model_id, max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_memory_utilization,
                  tensor_parallel_size=args.tensor_parallel_size, max_num_seqs=args.max_num_seqs)
    if args.cpu_offload_gb:
        llm_kw["cpu_offload_gb"] = args.cpu_offload_gb
    t_load = time.time()
    llm = LLM(**llm_kw)
    load_s = time.time() - t_load
    tok = llm.get_tokenizer()
    prompts = [render(tok, r["question"], args.family, args.effort) for r in rows]
    params = SamplingParams(temperature=temp, top_p=top_p, max_tokens=args.max_tokens,
                            seed=args.sampling_seed, skip_special_tokens=False)

    t0 = time.time()
    outs = llm.generate(prompts, params)
    gen_s = time.time() - t0

    recs = []
    for r, p, o in zip(rows, prompts, outs):
        c = o.outputs[0]
        reasoning, answer, n_r, n_a, left = split_output(tok, c.token_ids, c.text, args.family)
        steps = segment_steps(reasoning)
        # No answer section (cut off while still reasoning) means no answer was
        # given: graded wrong for every model. Falling back to the last number
        # in the reasoning credited a truncated GPT-OSS output in the smoke test.
        ans = extract_answer(answer) if left else ""
        recs.append({
            "id": r["id"], "level": r.get("level"), "truth": r["answer"],
            "answer": ans, "correct": int(answers_match(ans, r["answer"])),
            "reasoning_tokens": n_r, "answer_tokens": n_a, "total_tokens": len(c.token_ids),
            "reasoning_steps": len(steps),
            "mean_step_tokens": round(n_r / len(steps), 1) if steps else None,
            "finish_reason": c.finish_reason,
            "truncated": int(c.finish_reason == "length" or not left),
            "prompt_tokens": len(o.prompt_token_ids or []),
            "raw_text": c.text,
        })

    with open(os.path.join(args.out, "records.jsonl"), "w", encoding="utf-8") as fh:
        for x in recs:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")

    def col(k):
        return [x[k] for x in recs]

    def q(xs, p):
        s = sorted(xs)
        return s[min(len(s) - 1, int(p * len(s)))]

    n = len(recs)
    summ = {
        "model_id": args.model_id, "family": args.family, "reasoning_effort": args.effort,
        "n": n, "accuracy": sum(col("correct")) / n, "correct": sum(col("correct")),
        "reasoning_tokens_mean": st.mean(col("reasoning_tokens")),
        "reasoning_tokens_median": st.median(col("reasoning_tokens")),
        "reasoning_tokens_p90": q(col("reasoning_tokens"), 0.9),
        "answer_tokens_mean": st.mean(col("answer_tokens")),
        "total_tokens_mean": st.mean(col("total_tokens")),
        "reasoning_steps_mean": st.mean(col("reasoning_steps")),
        "reasoning_steps_median": st.median(col("reasoning_steps")),
        "reasoning_steps_p90": q(col("reasoning_steps"), 0.9),
        "truncated_pct": 100 * sum(col("truncated")) / n,
        "generation_s": round(gen_s, 1), "load_s": round(load_s, 1),
        "output_tokens_per_s": round(sum(col("total_tokens")) / gen_s, 1),
        "sampling": {"temperature": temp, "top_p": top_p, "max_tokens": args.max_tokens,
                     "seed": args.sampling_seed},
        "engine": {"vllm": vllm.__version__, **{k: v for k, v in llm_kw.items() if k != "model"}},
        "git_commit": _git("rev-parse", "HEAD") or None,
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "command": " ".join([sys.executable] + sys.argv),
        "rendered_prompt_example": prompts[0],
    }
    json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("rendered_prompt_example", "engine")}, indent=2))
    print(f"\nRecords: {os.path.join(args.out, 'records.jsonl')}")


if __name__ == "__main__":
    main()
