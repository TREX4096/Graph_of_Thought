"""
Prompts for the step-entropy experiment on GSM8K and MATH-500.
==============================================================

Three prompts, matching the three stages of the paper's static-pruning
protocol:

  1. COT_PROMPT          generate a full reasoning chain
  2. (segment + prune)   handled in got/entropy.py, no model call
  3. build_compressed_prompt  hand the pruned chain back and ask only for
                              the final answer

Stage 3 is the measurement that matters. The model is shown its own
reasoning with most steps replaced by [SKIP], and must still produce the
right answer. If accuracy survives, those steps were not carrying the
result.

ANSWER_ONLY_PROMPT is the no-reasoning control - the floor that any
compression scheme has to beat to be worth anything.
"""

from __future__ import annotations

COT_PROMPT = """Solve the following problem. Reason step by step, putting each step on its own line with a blank line between steps.

End your response with the final answer on its own line, in the form:
Final answer: <answer>

Problem: {question}
"""


# The prompt used by the paper's official implementation
# (staymylove/COT_Compresstion_via_Step_entropy @ 48cbfcf,
# build_complete_thinking_dataset.py and build_masking_thinking_dataset.py),
# copied verbatim including the f-string's leading newline and indentation.
# Sent as the only (user) message, with no system prompt.
#
# COT_PROMPT above asks for "each step on its own line ... Final answer:",
# and on DeepSeek-R1-Distill-Qwen-7B that moves most of the working AFTER
# </think> into a formatted write-up - leaving only a few sentences inside
# the think block for entropy pruning to act on (diagnostic, 2026-11-19).
OFFICIAL_COT_PROMPT = """
    The following is a math problem:

    [Math Problem]

    {question}

    Your task is to solve it step by step. Please put your final answer in \\boxed{{}}.

    """


ANSWER_ONLY_PROMPT = """Solve the following problem. Give only the final answer, with no reasoning.

Respond with exactly one line, in the form:
Final answer: <answer>

Problem: {question}
"""


# Stage 3 is a CONTINUATION, not a new question.
#
# The paper places the compressed chain inside the think context - after the
# query, before </think> - so the model resumes its own partial reasoning and
# writes only the answer. An earlier version of this file instead opened a
# fresh user turn containing a "Reasoning:" block, which is a different task:
# read someone else's working rather than finish your own. On a reasoning
# model that is out of distribution, and it showed - the full-chain baseline
# came in 19 points below the paper's and every pruning strategy collapsed to
# the same accuracy, which is what you see when the supplied chain is being
# ignored.
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


def build_compressed_prefill(chain: str, think_tags: bool = True,
                             answer_cue: str = "Final answer:") -> str:
    """Assistant-turn prefill holding the pruned chain.

    Returned text is appended after the generation prompt, so the model
    continues from it. With ``think_tags`` the chain is wrapped so a
    reasoning model sees a completed think block and moves to the answer;
    without them it is plain prefilled reasoning, which suits an instruct
    model that never emits think tags at all.

    ``answer_cue`` is appended after the chain. The default forces a terse
    answer line (the protocol before 2026-11-19). ``""`` reproduces the
    official implementation: close the think block and let the model write
    its answer section freely (``...\\n</think>\\n\\n``), graded from \\boxed{}.
    """
    body = chain.strip()
    if think_tags:
        return f"{THINK_OPEN}\n{body}\n{THINK_CLOSE}\n\n{answer_cue}"
    return f"{body}\n\n{answer_cue}"


def build_compressed_prompt(question: str, chain: str) -> str:
    """Deprecated: kept so older result scripts still import cleanly.

    Use :func:`build_compressed_prefill` with the prompt from
    :data:`COT_PROMPT`. See the note above on why a separate user turn
    measures the wrong thing.
    """
    return COT_PROMPT.format(question=question.strip())


# No-thinking control for reasoning models. The old ANSWER_ONLY_PROMPT asks
# for no reasoning, but the R1 template opens <think> regardless and a short
# token budget cut the model off mid-thought (0/4 in the 2026-11-19
# diagnostic) - a measure of truncation, not of answering without reasoning.
# Instead the think block is closed for the model with this text, taken from
# the line left commented out in the official implementation
# (build_masking_thinking_dataset.py) and matching the "NoThinking" baseline
# of Ma et al. (2025), and the model then writes its answer section.
NO_THINKING_TEXT = "Okay, I think I have finished thinking."
