"""
Regression tests for the GSM8K / MATH-500 answer scorer.

Decision D-18 (commit 21bdf71) made four extraction/matching fixes and
removed a "substring" rule that produced false positives, but the cases were
never committed as tests. They are pinned here: both the formats that must
grade correct and the near-misses that must still grade wrong. A scorer
change that breaks either class changes headline accuracy silently.
"""

import pytest

from got.tasks.math_reasoning import answers_match, extract_answer


# ---------------------------------------------------------------- extraction
class TestExtractAnswer:
    def test_boxed_wins(self):
        assert extract_answer("so x = 3.\n\nFinal answer: \\boxed{18}") == "18"

    def test_nested_boxed_braces(self):
        assert extract_answer("\\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"

    def test_last_boxed(self):
        assert extract_answer("\\boxed{3} then corrected: \\boxed{4}") == "4"

    def test_answer_marker(self):
        assert extract_answer("Reasoning...\nFinal answer: 42") == "42"

    def test_html_leakage_keeps_whole_fraction(self):
        # D-18: the last-number fallback returned the denominator 15625.
        assert extract_answer('<span class="final-answer">448/15625') == "448/15625"

    def test_bare_surd_not_split(self):
        assert extract_answer("11\\sqrt{2}") == "11\\sqrt{2}"

    def test_last_number_fallback(self):
        assert extract_answer("She makes 9 * 2 = 18 dollars") == "18"

    def test_empty(self):
        assert extract_answer("") == ""


# ------------------------------------------------- must grade CORRECT (D-18)
@pytest.mark.parametrize("produced,truth", [
    ("11\\sqrt2", "11\\sqrt{2}"),                  # brace style
    ("x=5", "5"),                                  # assignment prefix
    ("x = 5", "5"),
    ("3 treeks", "3"),                             # trailing unit
    ("448/15625", "\\frac{448}{15625}"),           # the HTML case, after extraction
    ("\\frac{1}{2}", "0.5"),
    ("1/2", "\\dfrac{1}{2}"),
    ("$18", "18"),
    ("\\$460", "460"),                             # escaped dollar (2026-11-19 pilot)
    ("\\$16.00", "16"),
    ("\\$8,\\!096", "8096"),
    ("18.0", "18"),
    ("1,000", "1000"),
    ("90^\\circ", "90"),
    ("\\left(3, \\frac{\\pi}{2}\\right)", "\\left( 3, \\frac{\\pi}{2} \\right)"),
    ("(3,\\dfrac{\\pi}{2})", "\\left( 3, \\frac{\\pi}{2} \\right)"),
])
def test_equivalent_answers_match(produced, truth):
    assert answers_match(produced, truth)


# ----------------------------------------------- must grade WRONG (D-18)
@pytest.mark.parametrize("produced,truth", [
    ("\\dfrac{\\pi}{3}", "\\pi"),                  # wrong value
    ("7", "3, 5, 7"),                              # incomplete answer
    ("-2", "1,-2"),                                # missed root
    ("6", "5"),
    ("0.51", "0.5"),
    ("\\sqrt{3}", "3"),
    ("\\$65,\\!000", "70000"),                     # escaped dollar, wrong value
    ("", "5"),
    ("5", ""),
])
def test_wrong_answers_do_not_match(produced, truth):
    assert not answers_match(produced, truth)


@pytest.mark.xfail(strict=True, reason=(
    "Known false positive: normalise_answer deletes every comma (needed for "
    "'1,000' on GSM8K), so the tuple '1,2' collapses to '12'. Not fixed here; "
    "strict xfail so a fix is noticed."))
def test_comma_tuple_is_not_a_thousands_separator():
    assert not answers_match("12", "1,2")


# ------------------------------------------- answer stated inside <think>
from got.tasks.math_reasoning import states_answer


@pytest.mark.parametrize("step,final", [
    ("**Final Answer**\n\\boxed{p - q}", "p - q"),         # seen in R1 output
    ("Hence, the answer is p - q.", "p - q"),                # seen in R1 output
    ("So the final answer is 18.", "18"),
    ("That gives \\boxed{7}.", "8"),                         # explicit marker counts alone
])
def test_states_answer_true(step, final):
    assert states_answer(step, final)


@pytest.mark.parametrize("step,final", [
    ("She eats 3 eggs and bakes with 4, so 9 remain.", "18"),
    ("So the answer is 5 apples per box, but we need the total.", "40"),  # intermediate
    ("Let me check whether the answer is right.", "18"),
    ("", "18"),
])
def test_states_answer_false(step, final):
    assert not states_answer(step, final)
