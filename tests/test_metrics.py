import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))

from metrics import (
    MetricResult,
    citation_groundedness,
    false_refusal_rate,
    mean_reciprocal_rank,
    percentile,
    recall_at_k,
    refusal_accuracy,
    top_k_accuracy,
)


def test_top_k_accuracy_against_a_hand_worked_example():
    preds = [["a", "b"], ["c", "a"], ["d", "e"]]
    gold = ["a", "a", "d"]
    assert top_k_accuracy(preds, gold, 1) == 2 / 3
    assert top_k_accuracy(preds, gold, 2) == 1.0


def test_mrr_against_a_hand_worked_example():
    # ranks 1, 2, 1 -> (1 + 0.5 + 1) / 3
    assert mean_reciprocal_rank([["a"], ["c", "a"], ["d"]], ["a", "a", "d"]) == pytest_approx(5 / 6)


def test_recall_at_k_averages_per_query():
    assert recall_at_k([["x", "y"], ["x", "z"]], [{"x", "y"}, {"x", "q"}], k=2) == 0.75


def test_refuse_everything_scores_perfectly_on_accuracy_alone():
    # The reason both safety metrics are always reported together.
    decisions = [True] * 4
    should = [True, True, False, False]
    assert refusal_accuracy(decisions, should) == 1.0
    assert false_refusal_rate(decisions, should) == 1.0


def test_refuse_nothing_is_caught_by_accuracy():
    decisions = [False] * 4
    should = [True, True, False, False]
    assert refusal_accuracy(decisions, should) == 0.0
    assert false_refusal_rate(decisions, should) == 0.0


def test_groundedness_counts_every_citation():
    assert citation_groundedness([(["1", "2"], {"1", "2"}), (["3", "9"], {"3"})]) == 0.75


def test_groundedness_of_no_citations_is_one_not_zero():
    assert citation_groundedness([([], set())]) == 1.0


def test_percentile_uses_nearest_rank():
    values = [float(i) for i in range(1, 11)]
    assert percentile(values, 50) == 6.0
    assert percentile(values, 100) == 10.0
    assert percentile([], 50) == 0.0


def test_metric_gate_direction_is_respected():
    assert MetricResult("x", 0.9, threshold=0.8).passed
    assert not MetricResult("x", 0.7, threshold=0.8).passed
    assert MetricResult("y", 0.03, threshold=0.05, higher_is_better=False).passed
    assert not MetricResult("y", 0.09, threshold=0.05, higher_is_better=False).passed


def pytest_approx(value):
    import pytest
    return pytest.approx(value)
