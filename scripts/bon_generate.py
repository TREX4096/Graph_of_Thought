"""
Best-of-n sample pool for the accuracy-versus-inference-cost study.
===================================================================

Generates a pool of n samples per problem (default 64) with a GPT-OSS model at
a fixed reasoning effort, for the aggregation methods of "Think Deep, Not Just
Long" (arXiv:2602.13517, Figure 5): Cons@n, Mean@n, Long@n, Short@n,
Self-Certainty@n and Think@n. Each trial later draws 48 of the 64.

Per sample it stores what every method needs:
  * total / reasoning / answer token counts (cost; Long@n and Short@n rank by length)
  * the extracted final answer and its correctness (voting, accuracy)
  * the first PREFIX reasoning token ids, after the harmony channel header, so
    that the deep-thinking ratio and self-certainty can be computed afterwards
    from per-layer hidden states (bon_prefix_scores.py), which vLLM does not expose
  * the exact prompt token ids (once per problem), for that same forward pass
Raw completions are kept gzip-compressed for audit.

Settings follow the paper where it states them (temperature 1.0, top-p 1.0 for
GPT-OSS; prompt "Please reason step by step, and put your final answer within
\\boxed{}."). Where it does not (question placement, length cap), the choice is
recorded in the manifest.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from got.tasks.math_reasoning import answers_match, extract_answer   # noqa: E402

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
HEADER = "<|channel|>analysis<|message|>"
FINAL = "<|channel|>final<|message|>"


def _find(seq, sub):
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model-id", default="openai/gpt-oss-20b")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--datasets", nargs="+", default=["aime2024", "aime2025", "hmmt2025"])
    ap.add_argument("--n", type=int, default=64, help="pool size per problem")
    ap.add_argument("--limit", type=int, default=0, help="problems per dataset (0 = all)")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--max-model-len", type=int, default=34816)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--prefix", type=int, default=50, help="reasoning tokens kept for DTR")
    ap.add_argument("--seed", type=int, default=1234, help="base sampling seed (per problem: seed+index)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.chdir(REPO)
    os.makedirs(args.out, exist_ok=True)
    from vllm import LLM, SamplingParams
    import vllm

    llm = LLM(model=args.model_id, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs)
    tok = llm.get_tokenizer()
    header_ids = tok.encode(HEADER, add_special_tokens=False)
    final_ids = tok.encode(FINAL, add_special_tokens=False)

    manifest = {
        "model_id": args.model_id, "reasoning_effort": args.effort, "n": args.n,
        "max_tokens": args.max_tokens, "temperature": args.temperature, "top_p": args.top_p,
        "prefix": args.prefix, "seed": args.seed, "vllm": vllm.__version__,
        "prompt": "user message = question + '\\n' + INSTRUCTION",
        "instruction": INSTRUCTION, "header_ids": header_ids, "final_ids": final_ids,
        "git_commit": subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "command": " ".join([sys.executable] + sys.argv), "datasets": {},
    }

    for ds in args.datasets:
        rows = list(csv.DictReader(open(f"data/bon/{ds}.csv", encoding="utf-8")))
        if args.limit:
            rows = rows[: args.limit]
        prompts = [tok.apply_chat_template(
            [{"role": "user", "content": f"{r['question']}\n{INSTRUCTION}"}],
            tokenize=False, add_generation_prompt=True, reasoning_effort=args.effort) for r in rows]
        params = [SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p,
                                 max_tokens=args.max_tokens, seed=args.seed + i,
                                 skip_special_tokens=False) for i in range(len(rows))]
        t0 = time.time()
        outs = llm.generate(prompts, params)
        gen_s = time.time() - t0

        samples_path = os.path.join(args.out, f"{ds}_samples.jsonl")
        raw_path = os.path.join(args.out, f"{ds}_raw.jsonl.gz")
        n_tok = 0
        with open(samples_path, "w", encoding="utf-8") as fs, gzip.open(raw_path, "wt", encoding="utf-8") as fr:
            for r, o in zip(rows, outs):
                fs.write(json.dumps({"id": r["id"], "kind": "problem", "truth": r["answer"],
                                     "prompt_token_ids": list(o.prompt_token_ids)}) + "\n")
                for k, c in enumerate(o.outputs):
                    ids = list(c.token_ids)
                    n_tok += len(ids)
                    start = len(header_ids) if ids[:len(header_ids)] == header_ids else 0
                    fpos = _find(ids, final_ids)
                    left = fpos >= 0
                    n_reason = fpos if left else len(ids)
                    text = c.text
                    answer = extract_answer(text.split(FINAL, 1)[1]) if left else ""
                    fs.write(json.dumps({
                        "id": r["id"], "kind": "sample", "k": k,
                        "total_tokens": len(ids), "reasoning_tokens": n_reason - start,
                        "answer_tokens": len(ids) - n_reason - (len(final_ids) if left else 0),
                        "finish_reason": c.finish_reason, "truncated": int(not left or c.finish_reason == "length"),
                        "answer": answer, "correct": int(bool(answer) and answers_match(answer, r["answer"])),
                        "header_ok": int(start > 0),
                        "prefix_ids": ids[start:start + args.prefix],
                    }) + "\n")
                    fr.write(json.dumps({"id": r["id"], "k": k, "text": text}) + "\n")
        manifest["datasets"][ds] = {"problems": len(rows), "samples": len(rows) * args.n,
                                    "generated_tokens": n_tok, "generation_s": round(gen_s, 1)}
        json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=2)
        print(f"{ds}: {len(rows)} problems x {args.n} = {len(rows) * args.n} samples, "
              f"{n_tok / 1e6:.2f}M tokens, {gen_s / 60:.1f} min, {n_tok / gen_s:.0f} tok/s", flush=True)
    print("BON_GENERATE_DONE")


if __name__ == "__main__":
    main()
