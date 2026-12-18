"""
Deep-thinking ratio (DTR) and self-certainty on the first 50 reasoning tokens.
=============================================================================

Implements the two prefix scores of "Think Deep, Not Just Long"
(arXiv:2602.13517) that Think@n and Self-Certainty@n rank samples by.

For every generated prefix token y_t, a teacher-forced forward pass over
[prompt, channel header, prefix] gives the residual stream h_{t,l} after each
decoder layer l = 1..L at the position that predicts y_t. Each is projected to
the vocabulary with the model's own final norm and unembedding (logit lens):

    p_{t,l} = softmax(W_U norm(h_{t,l}))
    D_{t,l} = JSD(p_{t,L} || p_{t,l})              (base 2, in [0, 1])
    Dbar_{t,l} = min_{j <= l} D_{t,j}
    c_t = first l with Dbar_{t,l} <= g             (settling depth)
    deep-thinking token  <=>  c_t >= ceil(rho * L)
    DTR = mean over prefix tokens of [deep-thinking token]

with g = 0.5 and rho = 0.85 as in the paper. Self-certainty is the mean over
prefix tokens of KL(uniform || p_{t,L}) = -log|V| - mean_v log p_{t,L}(v).

Choices the paper does not state (recorded in the output manifest): base-2
JSD, final norm applied before W_U (standard logit lens), and the prefix taken
from the reasoning tokens after the GPT-OSS channel header.

Self-check: the layer-L projection is compared with the model's own logits.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import torch


def load_samples(run_dir):
    problems, samples = {}, []
    for path in sorted(glob.glob(os.path.join(run_dir, "*_samples.jsonl"))):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["kind"] == "problem":
                problems[r["id"]] = r["prompt_token_ids"]
            else:
                samples.append(r)
    return problems, samples


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--run", required=True, help="output dir of bon_generate.py")
    ap.add_argument("--model-id", default="openai/gpt-oss-20b")
    ap.add_argument("--g", type=float, default=0.5)
    ap.add_argument("--rho", type=float, default=0.85)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="samples (0 = all), for testing")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    try:
        from transformers import Mxfp4Config
        qkw = {"quantization_config": Mxfp4Config(dequantize=True)}
    except ImportError:
        qkw = {}
    man = json.load(open(os.path.join(args.run, "manifest.json")))
    header = man["header_ids"]
    problems, samples = load_samples(args.run)
    if args.limit:
        samples = samples[: args.limit]

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16,
                                                 device_map="cuda:0", attn_implementation="eager", **qkw)
    model.eval()
    layers = model.model.layers
    L = len(layers)
    norm, lm_head = model.model.norm, model.lm_head
    deep_from = math.ceil(args.rho * L)
    print(f"loaded {args.model_id}: L={L} layers, deep if settle layer >= {deep_from}, "
          f"{time.time() - t0:.0f}s, GPU mem {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

    captured = {}

    def hook(idx):
        def fn(_m, _i, out):
            captured[idx] = out[0] if isinstance(out, tuple) else out
        return fn
    handles = [layers[i].register_forward_hook(hook(i + 1)) for i in range(L)]

    out_path = os.path.join(args.run, "prefix_scores.jsonl")
    ln2 = math.log(2.0)
    checked = False
    n_done = 0
    with open(out_path, "w") as fo, torch.no_grad():
        # group by problem so a batch shares one prompt
        by_pid = {}
        for s in samples:
            by_pid.setdefault(s["id"], []).append(s)
        for pid, group in by_pid.items():
            prompt = problems[pid]
            for b in range(0, len(group), args.batch):
                chunk = [s for s in group[b:b + args.batch] if s["prefix_ids"]]
                if not chunk:
                    continue
                base = len(prompt) + len(header)
                seqs = [prompt + header + s["prefix_ids"] for s in chunk]
                T = max(len(x) for x in seqs)
                ids = torch.zeros((len(seqs), T), dtype=torch.long)
                mask = torch.zeros((len(seqs), T), dtype=torch.long)
                for i, x in enumerate(seqs):
                    ids[i, :len(x)] = torch.tensor(x); mask[i, :len(x)] = 1
                ids, mask = ids.cuda(), mask.cuda()
                captured.clear()
                out = model(input_ids=ids, attention_mask=mask, use_cache=False)
                P = max(len(s["prefix_ids"]) for s in chunk)
                pos = torch.arange(base - 1, base - 1 + P, device=ids.device)   # positions predicting prefix tokens
                valid = torch.zeros((len(chunk), P), dtype=torch.bool, device=ids.device)
                for i, s in enumerate(chunk):
                    valid[i, :len(s["prefix_ids"])] = True

                logp_L = torch.log_softmax(lm_head(norm(captured[L][:, pos, :])).float(), dim=-1)
                if not checked:
                    ref = torch.log_softmax(out.logits[:, pos, :].float(), dim=-1)
                    diff = (logp_L - ref).abs()[valid].max().item()
                    print(f"self-check: |logit-lens layer L - model logits| max = {diff:.2e}", flush=True)
                    checked = True
                p_L = logp_L.exp()
                V = logp_L.shape[-1]
                self_cert = (-math.log(V) - logp_L.mean(dim=-1))          # [B, P], nats
                running = torch.full(p_L.shape[:2], float("inf"), device=ids.device)
                settle = torch.full(p_L.shape[:2], L, dtype=torch.long, device=ids.device)
                settled = torch.zeros(p_L.shape[:2], dtype=torch.bool, device=ids.device)
                for l in range(1, L + 1):
                    if l == L:
                        D = torch.zeros(p_L.shape[:2], device=ids.device)
                    else:
                        logp_l = torch.log_softmax(lm_head(norm(captured[l][:, pos, :])).float(), dim=-1)
                        p_l = logp_l.exp()
                        m = 0.5 * (p_L + p_l)
                        logm = torch.log(m.clamp_min(1e-30))
                        D = 0.5 * (p_L * (logp_L - logm)).sum(-1) + 0.5 * (p_l * (logp_l - logm)).sum(-1)
                        D = D / ln2
                        del logp_l, p_l, m, logm
                    running = torch.minimum(running, D)
                    newly = (~settled) & (running <= args.g)
                    settle[newly] = l
                    settled |= newly
                deep = (settle >= deep_from) & valid
                for i, s in enumerate(chunk):
                    n = int(valid[i].sum())
                    fo.write(json.dumps({
                        "id": s["id"], "k": s["k"], "n_prefix": n,
                        "dtr": float(deep[i].sum()) / n,
                        "self_certainty": float(self_cert[i][valid[i]].mean()),
                        "mean_settle_layer": float(settle[i][valid[i]].float().mean()),
                    }) + "\n")
                n_done += len(chunk)
                del out, logp_L, p_L
            fo.flush()
            print(f"{pid}: {n_done}/{len(samples)} samples scored ({time.time() - t0:.0f}s)", flush=True)
    for h in handles:
        h.remove()
    json.dump({"g": args.g, "rho": args.rho, "L": L, "deep_from_layer": deep_from,
               "jsd_base": 2, "logit_lens_final_norm": True, "prefix_after_channel_header": True,
               "model_id": args.model_id, "dequantized_bf16": bool(qkw)},
              open(os.path.join(args.run, "prefix_scores_manifest.json"), "w"), indent=2)
    print("PREFIX_SCORES_DONE")


if __name__ == "__main__":
    main()
