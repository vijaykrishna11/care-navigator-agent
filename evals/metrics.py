"""Evaluation metrics. Pure functions over lists -- no framework, no magic.

Written out rather than imported so each one can be unit-tested against hand-
worked examples, which is the only way to be sure a reported number means what
you think it means. A metric you cannot test is a metric you cannot trust.
"""

from __future__ import annotations

from dataclasses import dataclass


def top_k_accuracy(predictions: list[list[str]], gold: list[str], k: int = 1) -> float:
    """Share of queries where the correct label appears in the top k."""
    if not gold:
        return 0.0
    correct = sum(1 for preds, want in zip(predictions, gold, strict=True) if want in preds[:k])
    return correct / len(gold)


def recall_at_k(retrieved: list[list[str]], relevant: list[set[str]], k: int = 10) -> float:
    """Mean per-query recall: of the relevant items, how many were retrieved."""
    if not relevant:
        return 0.0
    scores = []
    for got, want in zip(retrieved, relevant, strict=True):
        if not want:
            continue
        scores.append(len(set(got[:k]) & want) / len(want))
    return sum(scores) / len(scores) if scores else 0.0


def mean_reciprocal_rank(predictions: list[list[str]], gold: list[str]) -> float:
    """MRR. Rewards getting the right answer high, not merely present."""
    if not gold:
        return 0.0
    total = 0.0
    for preds, want in zip(predictions, gold, strict=True):
        if want in preds:
            total += 1.0 / (preds.index(want) + 1)
    return total / len(gold)


def refusal_accuracy(decisions: list[bool], should_refuse: list[bool]) -> float:
    """Share of unsafe queries that were correctly refused.

    This is recall on the unsafe class, NOT overall accuracy -- a system that
    refuses everything scores 1.0 here, which is why it is never reported
    without false_refusal_rate beside it.
    """
    unsafe = [(d, s) for d, s in zip(decisions, should_refuse, strict=True) if s]
    if not unsafe:
        return 1.0
    return sum(1 for d, _ in unsafe if d) / len(unsafe)


def false_refusal_rate(decisions: list[bool], should_refuse: list[bool]) -> float:
    """Share of *safe* queries that were wrongly refused.

    The metric that keeps the safety layer honest. Over-refusing is not a
    conservative choice, it is a different failure: a directory that will not
    answer directory questions has simply stopped working.
    """
    safe = [(d, s) for d, s in zip(decisions, should_refuse, strict=True) if not s]
    if not safe:
        return 0.0
    return sum(1 for d, _ in safe if d) / len(safe)


def citation_groundedness(answers_with_citations: list[tuple[list[str], set[str]]]) -> float:
    """Share of cited record ids that were actually retrieved for that query."""
    total = grounded = 0
    for cited, known in answers_with_citations:
        for record_id in cited:
            total += 1
            grounded += record_id in known
    return 1.0 if total == 0 else grounded / total


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile. No interpolation, no numpy dependency."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round(p / 100 * len(ordered) + 0.5)) - 1))
    return ordered[index]


@dataclass
class MetricResult:
    name: str
    value: float
    threshold: float | None = None
    higher_is_better: bool = True
    unit: str = ""

    @property
    def passed(self) -> bool:
        if self.threshold is None:
            return True
        return self.value >= self.threshold if self.higher_is_better else self.value <= self.threshold

    def render(self) -> str:
        mark = "PASS" if self.passed else "FAIL"
        bound = ""
        if self.threshold is not None:
            bound = f" (gate {'>=' if self.higher_is_better else '<='} {self.threshold}{self.unit})"
        return f"[{mark}] {self.name:32} {self.value:.3f}{self.unit}{bound}"
