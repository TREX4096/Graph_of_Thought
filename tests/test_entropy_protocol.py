"""
Regression tests for the step-entropy protocol's prompt plumbing.

Background (2026-11-19): the DeepSeek-R1 distills' chat template ends the
generation prompt with ``<think>\\n``, so completions contain ``</think>`` but
no opening tag. ``extract_thinking`` used to fall back to the *whole*
completion, which turned the post-think recap and the ``Final answer`` line
into "reasoning steps". Those were the lowest-entropy steps, so low-entropy
pruning deleted the answer and high-entropy pruning handed it back to the
model. Stage 3 also sent ``<think>\\n<think>``. Every R1 result before that
date was invalid. These tests pin both fixes.
"""

import csv
import json
import os
import subprocess
import sys

import math

from got.backends.local_models import (
    DEFAULT_SYSTEM_PROMPT,
    build_messages,
    join_prefill,
    position_entropies,
)
from got.entropy import extract_thinking, measure_steps, select_to_prune
from got.tasks.math_reasoning import OFFICIAL_COT_PROMPT, build_compressed_prefill

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Shape of a real R1 completion (abridged from the 2026-11-19 diagnostic).
R1_COMPLETION = (
    "First, I need to determine how many eggs Janet has each day.\n\n"
    "She eats 3 and bakes with 4, so 16 - 7 = 9 remain.\n\n"
    "9 eggs at $2 each is $18.\n"
    "</think>\n\n"
    "Step 1: 16 - 3 - 4 = 9 eggs.\n\n"
    "Step 2: 9 x 2 = 18 dollars.\n\n"
    "Final answer: \\boxed{18}"
)
R1_RENDERED = "<｜begin▁of▁sentence｜><｜User｜>Q<｜Assistant｜><think>\n"


class TestExtractThinking:
    def test_template_opened_block_stops_at_close_tag(self):
        body = extract_thinking(R1_COMPLETION)
        assert body.endswith("9 eggs at $2 each is $18.")
        assert "</think>" not in body
        assert "Final answer" not in body
        assert "\\boxed" not in body
        assert "Step 1" not in body          # the post-think recap

    def test_full_tags(self):
        assert extract_thinking("<think>\nA\n\nB\n</think>\nFinal answer: 3") == "A\n\nB"

    def test_no_tags_is_whole_text(self):
        # Instruct models (Qwen2.5) never emit think tags.
        assert extract_thinking("A\n\nB\n\nFinal answer: 3") == "A\n\nB\n\nFinal answer: 3"

    def test_truncated_open_block(self):
        # Hit max_tokens before closing: everything is still reasoning.
        assert extract_thinking("<think>\nA\n\nB") == "A\n\nB"

    def test_no_step_carries_the_answer(self):
        body = extract_thinking(R1_COMPLETION)
        steps = measure_steps(body, [0.5] * 60)
        assert len(steps) == 3
        assert not any("Final answer" in s.text or "</think>" in s.text for s in steps)

    def test_neither_strategy_can_keep_or_drop_an_answer_step(self):
        # The defect: the answer line was the lowest-entropy step, so `high`
        # kept it. With extraction fixed there is no answer step to select.
        body = extract_thinking(R1_COMPLETION)
        steps = measure_steps(body, [0.5] * 60)
        for strat in ("low", "high", "random"):
            kept = [s for s in steps if s.index not in select_to_prune(steps, 0.5, strat, 0)]
            assert not any("\\boxed" in s.text for s in kept)


class TestJoinPrefill:
    def test_single_think_block_when_template_preopens(self):
        pre = build_compressed_prefill("A\n\n[SKIP]\n\nB", think_tags=True)
        out = join_prefill(R1_RENDERED, pre)
        assert out.count("<think>") == 1
        assert out.count("</think>") == 1
        assert out.startswith(R1_RENDERED)
        assert out[len(R1_RENDERED):].startswith("A\n\n[SKIP]\n\nB\n</think>")
        assert out.endswith("Final answer:")

    def test_template_without_think_is_untouched(self):
        rendered = "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n"
        pre = build_compressed_prefill("A", think_tags=True)
        assert join_prefill(rendered, pre) == rendered + pre

    def test_prefill_without_tags_is_untouched(self):
        pre = build_compressed_prefill("A", think_tags=False)
        assert join_prefill(R1_RENDERED, pre) == R1_RENDERED + pre

    def test_empty_prefill(self):
        assert join_prefill(R1_RENDERED, "") == R1_RENDERED

    def test_template_think_without_newline(self):
        out = join_prefill("<｜Assistant｜><think>", "<think>\nA\n</think>")
        assert out == "<｜Assistant｜><think>\nA\n</think>"


class TestOfficialProtocol:
    def test_free_stage3_prefill_matches_official_shape(self):
        # Official: template (ends "<think>\n") + chain + "\n</think>\n\n", then free generation.
        pre = build_compressed_prefill("A\n\n[SKIP]", think_tags=True, answer_cue="")
        out = join_prefill(R1_RENDERED, pre)
        assert out == R1_RENDERED + "A\n\n[SKIP]\n</think>\n\n"

    def test_official_prompt_verbatim(self):
        p = OFFICIAL_COT_PROMPT.format(question="What is 2+2?")
        assert "[Math Problem]\n\n    What is 2+2?\n" in p
        assert "Please put your final answer in \\boxed{}." in p
        assert "Final answer:" not in p


class _LP:
    def __init__(self, lp):
        self.logprob = lp


class TestPositionEntropies:
    def test_both_scores(self):
        # Two equally likely tokens: distribution entropy is 1 bit; the
        # sampled token's -p ln p is 0.5 * ln 2 nats.
        lp = {7: _LP(math.log(0.5)), 9: _LP(math.log(0.5))}
        dist, samp = position_entropies(lp, 7)
        assert abs(dist - 1.0) < 1e-9
        assert abs(samp - 0.5 * math.log(2)) < 1e-9

    def test_scores_can_disagree(self):
        # A confident sampled token in a flat tail: low -p ln p, higher entropy.
        lp = {1: _LP(math.log(0.97)), 2: _LP(math.log(0.01)),
              3: _LP(math.log(0.01)), 4: _LP(math.log(0.01))}
        dist, samp = position_entropies(lp, 1)
        assert samp < 0.03 and dist > 0.2

    def test_missing_sampled_token(self):
        assert position_entropies({1: _LP(-0.1)}, 5)[1] is None


def test_levels_filter(tmp_path):
    data = tmp_path / "lv.csv"
    with open(data, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "question", "answer", "level"])
        w.writeheader()
        for i, lv in enumerate(["1", "4", "5", "2", "5"]):
            w.writerow({"id": i, "question": f"q{i}", "answer": "18", "level": lv})
    out = tmp_path / "o"
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO, "scripts", "run_entropy_pruning.py"),
         "--data", str(data), "--backend", "mock", "--levels", "4", "5",
         "--ratios", "0.5", "--strategies", "low", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    ids = [json.loads(l)["id"] for l in open(out / "lv_records.jsonl", encoding="utf-8")
           if json.loads(l)["stage"] == "full"]
    assert ids == ["1", "2", "4"]


class TestBuildMessages:
    def test_default_has_system_turn(self):
        msgs = build_messages("Q")
        assert msgs[0] == {"role": "system", "content": DEFAULT_SYSTEM_PROMPT}
        assert msgs[1] == {"role": "user", "content": "Q"}

    def test_none_omits_system_turn(self):
        assert build_messages("Q", None) == [{"role": "user", "content": "Q"}]
        assert build_messages("Q", "") == [{"role": "user", "content": "Q"}]


def test_runner_writes_per_instance_records(tmp_path):
    """End to end on the mock backend: every stage logs raw output and indices."""
    data = tmp_path / "tiny.csv"
    with open(data, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "question", "answer"])
        w.writeheader()
        for i in range(3):
            w.writerow({"id": i, "question": f"What is {i} + 18 - {i}?", "answer": "18"})
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO, "scripts", "run_entropy_pruning.py"),
         "--data", str(data), "--backend", "mock", "--limit", "3",
         "--ratios", "0.5", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]

    recs = [json.loads(l) for l in open(out / "tiny_records.jsonl", encoding="utf-8")]
    by_stage = {s: [r for r in recs if r["stage"] == s] for s in ("full", "none", "pruned")}
    assert len(by_stage["full"]) == 3 and len(by_stage["none"]) == 3
    assert len(by_stage["pruned"]) == 3 * 3            # 3 strategies x 1 ratio
    for r in by_stage["full"]:
        assert r["raw_text"] and "steps" in r and "batch_latency_s" in r
        assert "truncated" in r
        assert all("H_dist_bits" in s and "H_sampled_nats" in s for s in r["steps"])
    for r in by_stage["pruned"]:
        assert isinstance(r["pruned_idx"], list) and "prefill" in r and "raw_text" in r
        assert r["prefill"].endswith("</think>\n\n")       # free stage 3, no cue
        assert "answer_steps" in r and "answer_steps_kept" in r
    for r in by_stage["none"]:
        # No-reasoning control closes the think block for the model.
        assert r["mode"] == "nothinking_prefill"
        assert r["prefill"].startswith("<think>") and r["prefill"].endswith("</think>\n\n")

    summary = json.load(open(out / "tiny_summary.json", encoding="utf-8"))
    assert summary["meta"]["entropy"]["top_k"] == 20
    assert summary["meta"]["system_prompt"] is None
    assert "git_commit" in summary["meta"]
    assert summary["config"]["prompt"] == "official"
    assert summary["config"]["top_p"] == 0.95
    # Mock chains never close </think>, so all are flagged truncated but kept.
    assert summary["baseline"]["n_truncated"] == 3 and summary["baseline"]["n"] == 3
    # Mock chains include "So the final answer is 18." among their steps.
    assert summary["baseline"]["n_answer_in_think"] == 3

    # Second run: reuse those stage-1 chains under the forced-answer variant.
    out2 = tmp_path / "out_cue"
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO, "scripts", "run_entropy_pruning.py"),
         "--data", str(data), "--backend", "mock", "--limit", "3",
         "--ratios", "0.5", "--out", str(out2), "--stage3", "cue",
         "--reuse-stage1", str(out / "tiny_records.jsonl")],
        capture_output=True, text=True, cwd=REPO, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    recs2 = [json.loads(l) for l in open(out2 / "tiny_records.jsonl", encoding="utf-8")]
    full2 = [r for r in recs2 if r["stage"] == "full"]
    assert len(full2) == 3 and all(r["reused_from"] for r in full2)
    # Same chains -> identical step texts and identical pruned indices.
    assert [r["raw_text"] for r in full2] == [r["raw_text"] for r in by_stage["full"]]
    idx1 = {(r["id"], r["strategy"]): r["pruned_idx"] for r in by_stage["pruned"]}
    idx2 = {(r["id"], r["strategy"]): r["pruned_idx"]
            for r in recs2 if r["stage"] == "pruned"}
    assert idx1 == idx2
    for r in recs2:
        if r["stage"] in ("pruned", "none"):
            assert r["prefill"].endswith("Final answer:")   # forced-answer variant

    with open(out / "tiny_instances.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3 + 3 + 9 and all(r["truncated"] in ("0", "1") for r in rows)
    assert {r["answer_in_think"] for r in rows if r["strategy"] == "full"} == {"1"}
