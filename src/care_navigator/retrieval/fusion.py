"""Reciprocal Rank Fusion.

Chosen over score-weighted blending because BM25 scores and cosine similarities
live on incompatible scales, and any normalisation between them needs tuning
per corpus. RRF uses only the *ranks*, so it needs no tuning and degrades
gracefully when one retriever returns nothing.

Reference: Cormack, Clarke & Buettcher, "Reciprocal Rank Fusion outperforms
Condorcet and individual Rank Learning Methods" (SIGIR 2009). k=60 is their
reported default and we have not found reason to move it -- see DECISIONS.md.
"""

from __future__ import annotations

from dataclasses import dataclass

RRF_K = 60


@dataclass(frozen=True)
class FusedResult:
    doc_id: str
    score: float
    rank: int
    contributions: dict[str, int]  # retriever name -> that retriever's rank


def reciprocal_rank_fusion(
    rankings: dict[str, list[str]],
    k: int = RRF_K,
    weights: dict[str, float] | None = None,
    top_k: int | None = None,
) -> list[FusedResult]:
    """Fuse several ranked lists of document ids.

    `rankings` maps a retriever name to its ranked doc_ids, best first.
    A document absent from a retriever's list simply contributes nothing from
    that retriever -- it is not penalised, which is what makes RRF robust when
    one retriever has no opinion.
    """
    if not rankings:
        return []

    weights = weights or {}
    totals: dict[str, float] = {}
    contributions: dict[str, dict[str, int]] = {}

    for retriever, doc_ids in rankings.items():
        weight = weights.get(retriever, 1.0)
        for position, doc_id in enumerate(doc_ids, start=1):
            totals[doc_id] = totals.get(doc_id, 0.0) + weight / (k + position)
            contributions.setdefault(doc_id, {})[retriever] = position

    ordered = sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))
    if top_k is not None:
        ordered = ordered[:top_k]

    return [
        FusedResult(doc_id=doc_id, score=score, rank=i, contributions=contributions[doc_id])
        for i, (doc_id, score) in enumerate(ordered, start=1)
    ]
