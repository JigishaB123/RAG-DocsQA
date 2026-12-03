import pytest

from rag.evaluation import contains_fact, grade, matches_key_fact


@pytest.mark.parametrize(
    ("answer", "fact", "expected"),
    [
        ("The family premium is $1,236 per month.", "1,236", True),
        ("The family premium is $1236 per month.", "1,236", True),
        ("Call 1.800.555.0155.", "555.0155", True),
        ("Brian Choi heads it.", "brian choi", True),
        ("Coverage until AGE 26.", "26", True),
        ("Coverage until age 260.", "26", False),  # word boundary on numbers
        ("No, existing patients only.", "No", True),
        ("He is not accepting.", "No", False),  # "no" must not match "not"
        ("I don't know.", "No", False),  # ...or "know"
        ("costs 20% up to $250", "20%", True),
        ("It is valid for 90 days or 6 visits.", "90 days", True),
        ("Due January 9, 2027.", "January 9, 2027", True),
        ("Due January 19, 2027.", "January 9, 2027", False),
    ],
)
def test_contains_fact(answer, fact, expected):
    assert contains_fact(answer, fact) is expected


def test_grade_verdicts():
    assert grade(True, ["35"], "The copay is $35 [1].", refused=False) == "correct"
    assert grade(True, ["35"], "I don't know... but it is $35.", refused=True) == "hedged"
    assert grade(True, ["35"], "I don't know.", refused=True) == "false_refusal"
    assert grade(True, ["35", "referral"], "The copay is $35.", refused=False) == "wrong"
    assert grade(False, [], "I don't know.", refused=True) == "correct"
    assert grade(False, [], "The Diamond plan costs $900.", refused=False) == "hallucinated"


def test_key_fact_alternatives():
    assert matches_key_fact("Not for non-emergency care.", "emergency|emergencies")
    assert matches_key_fact("Only emergencies.", "emergency|emergencies")
    assert not matches_key_fact("Only urgent care.", "emergency|emergencies")
