"""Specialty routing: lay language in, NUCC taxonomy codes out.

The routing strategy is a cascade, and the cascade is the point of this module:

    1. Hybrid retrieval (BM25 + dense, fused with RRF) runs on every query.
       It is cheap, local, and has no per-query cost.
    2. A confidence score is computed from the fused result's *margin*.
    3. Only low-confidence queries are escalated to an LLM.

Most queries never reach step 3. EVALUATION.md reports the escalation rate and
the accuracy delta, which together are the argument for the cascade: if the LLM
only improved accuracy on queries we already got right, it would not be worth
its latency or its cost.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ingest.taxonomy import TaxonomyEntry, as_documents, by_code
from ..schemas import AgeBand, TaxonomyMatch
from .bm25 import BM25Index, build_index
from .embeddings import DenseIndex, Embedder
from .fusion import reciprocal_rank_fusion

# Weighting between retrievers in the fusion. Dense is weighted slightly lower
# because the offline fallback embedder is lexical; with a real embedding model
# configured, parity (1.0/1.0) scored marginally better on the dev split.
DEFAULT_WEIGHTS = {"bm25": 1.0, "dense": 0.9}

# Below this margin the top result is not meaningfully ahead of the runner-up,
# which is exactly when an LLM's world knowledge earns its cost. Tuned on the
# dev split -- see EVALUATION.md for the sweep.
ESCALATION_MARGIN = 0.18

# Paediatric queries get a modest boost on paediatric codes rather than a hard
# filter. A hard filter would hide general Pediatrics when a sub-specialty has
# no provider in range, which is a common and clinically reasonable fallback.
PAEDIATRIC_BOOST = 1.25

# The mirror of the boost, and it is not optional. An earlier version applied
# the boost without a penalty, and "dentist for my mom, she's on Medicare"
# routed to Pediatric Dentistry -- because the paediatric document repeats the
# word "dentist" across its aliases and so wins on term frequency alone.
# Age is a two-sided signal: if it can promote a paediatric code it must also
# be able to demote one.
ADULT_PENALTY = 0.70


@dataclass
class RoutingResult:
    matches: list[TaxonomyMatch]
    confidence: float
    escalated: bool = False
    strategy: str = "hybrid"
    bm25_top: list[str] | None = None
    dense_top: list[str] | None = None

    @property
    def top_code(self) -> str | None:
        return self.matches[0].code if self.matches else None


class SpecialtyRouter:
    def __init__(
        self,
        entries: list[TaxonomyEntry],
        embedder: Embedder | None = None,
        weights: dict[str, float] | None = None,
        escalation_margin: float = ESCALATION_MARGIN,
    ) -> None:
        self.entries = entries
        self.by_code = by_code(entries)
        self.documents = as_documents(entries)
        self.weights = weights or dict(DEFAULT_WEIGHTS)
        self.escalation_margin = escalation_margin

        self.bm25: BM25Index = build_index(self.documents)
        self.dense: DenseIndex | None = None
        if embedder is not None:
            self.dense = DenseIndex(embedder).build(self.documents)

    # -- scoring ----------------------------------------------------------

    def route(
        self,
        text: str,
        age_band: AgeBand = AgeBand.UNKNOWN,
        top_k: int = 5,
        candidate_depth: int = 25,
    ) -> RoutingResult:
        """Retrieve and fuse. Never calls an LLM -- escalation is the caller's
        decision, made on the `confidence` this returns."""
        bm25_hits = self.bm25.search(text, top_k=candidate_depth)
        rankings: dict[str, list[str]] = {"bm25": [code for code, _ in bm25_hits]}

        dense_hits: list[tuple[str, float]] = []
        if self.dense is not None:
            dense_hits = self.dense.search(text, top_k=candidate_depth)
            rankings["dense"] = [code for code, _ in dense_hits]

        fused = reciprocal_rank_fusion(rankings, weights=self.weights)
        if not fused:
            return RoutingResult(matches=[], confidence=0.0, strategy="hybrid")

        scores = {r.doc_id: r.score for r in fused}

        if age_band is not AgeBand.UNKNOWN:
            adult = age_band in (AgeBand.ADULT, AgeBand.OLDER_ADULT)
            for code in scores:
                entry = self.by_code.get(code)
                if entry is None or not entry.paediatric:
                    continue
                scores[code] *= ADULT_PENALTY if adult else PAEDIATRIC_BOOST

        ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]

        matches = [
            TaxonomyMatch(
                code=code,
                display=self.by_code[code].display if code in self.by_code else code,
                score=round(score, 6),
                rank=rank,
            )
            for rank, (code, score) in enumerate(ordered, start=1)
        ]

        return RoutingResult(
            matches=matches,
            confidence=self._confidence(ordered),
            strategy="hybrid",
            bm25_top=[c for c, _ in bm25_hits[:5]],
            dense_top=[c for c, _ in dense_hits[:5]],
        )

    @staticmethod
    def _confidence(ordered: list[tuple[str, float]]) -> float:
        """Relative margin between the top two results.

        Absolute RRF scores are not comparable across queries -- they depend on
        how many retrievers fired and how deep the candidate list ran. The
        *relative* margin is comparable, and it is what actually correlates with
        correctness: a query where two specialties tie is a query where the
        lexical signal genuinely does not decide.
        """
        if not ordered:
            return 0.0
        if len(ordered) == 1:
            return 1.0
        top, second = ordered[0][1], ordered[1][1]
        if top <= 0:
            return 0.0
        return max(0.0, min(1.0, (top - second) / top))

    def should_escalate(self, result: RoutingResult) -> bool:
        return (not result.matches) or result.confidence < self.escalation_margin

    # -- introspection ----------------------------------------------------

    def explain(self, text: str, code: str) -> dict[str, object]:
        """Why did this code score where it did? Used when an eval regresses."""
        return {
            "code": code,
            "display": self.by_code[code].display if code in self.by_code else None,
            "document": self.documents.get(code),
            "bm25_terms": self.bm25.explain(text, code),
            "bm25_rank": _rank_of(code, [c for c, _ in self.bm25.search(text, 50)]),
            "dense_rank": (
                _rank_of(code, [c for c, _ in self.dense.search(text, 50)])
                if self.dense is not None
                else None
            ),
        }


def _rank_of(code: str, ordered: list[str]) -> int | None:
    return ordered.index(code) + 1 if code in ordered else None
