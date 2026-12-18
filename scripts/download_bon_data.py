"""
Fetch the best-of-n math benchmarks: AIME 2024, AIME 2025, HMMT February 2025.
=============================================================================

Used by the accuracy-versus-inference-cost study (aggregation over n samples,
after "Think Deep, Not Just Long", arXiv:2602.13517, Figure 5).

Sources (public, ungated Hugging Face datasets):
  AIME 2024  HuggingFaceH4/aime_2024     (30 problems)
  AIME 2025  MathArena/aime_2025         (30 problems)
  HMMT 2025  MathArena/hmmt_feb_2025     (30 problems)

Writes data/bon/<name>.csv with columns id, dataset, question, answer, and
a SHA-256 manifest, and refuses to continue if a set does not have 30 rows.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "data", "bon")

SOURCES = {
    "aime2024": ("HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet"),
    "aime2025": ("MathArena/aime_2025", "data/train-00000-of-00001.parquet"),
    "hmmt2025": ("MathArena/hmmt_feb_2025", "data/train-00000-of-00001.parquet"),
}
QUESTION_KEYS = ("problem", "question", "Problem")
ANSWER_KEYS = ("answer", "Answer", "solution_answer")


def pick(row: dict, keys) -> str:
    for k in keys:
        if k in row and row[k] is not None and str(row[k]).strip():
            return str(row[k]).strip()
    raise KeyError(f"none of {keys} in {list(row)}")


def main() -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    os.makedirs(OUT, exist_ok=True)
    manifest = {}
    for name, (repo_id, fname) in SOURCES.items():
        path = hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset")
        df = pd.read_parquet(path)
        rows = df.to_dict("records")
        if len(rows) != 30:
            sys.exit(f"{name}: expected 30 problems, got {len(rows)}")
        out_rows = [{"id": f"{name}-{i:02d}", "dataset": name,
                     "question": pick(r, QUESTION_KEYS), "answer": pick(r, ANSWER_KEYS)}
                    for i, r in enumerate(rows)]
        dest = os.path.join(OUT, f"{name}.csv")
        with open(dest, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["id", "dataset", "question", "answer"])
            w.writeheader(); w.writerows(out_rows)
        sha = hashlib.sha256(open(dest, "rb").read()).hexdigest()
        manifest[name] = {"source": repo_id, "file": fname, "rows": len(out_rows),
                          "columns": list(df.columns), "sha256": sha}
        print(f"{name}: {len(out_rows)} problems from {repo_id}  sha256 {sha[:16]}  "
              f"e.g. answer {out_rows[0]['answer']!r}")
    json.dump(manifest, open(os.path.join(OUT, "MANIFEST.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
