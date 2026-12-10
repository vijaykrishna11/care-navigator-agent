"""Output guardrail: nothing leaves without a record behind it.

Two enforcement passes:

1. **Citation resolution.** Every segment that names a provider must carry at
   least one citation, and every citation must resolve to an NPI that a tool
   call actually returned during this request. A model that invents a plausible
   provider fails here rather than reaching the user.

2. **Claim-type filtering.** The directory has no basis for superlatives,
   rankings, or quality judgements, so the system does not make them -- not
   softened, removed. Likewise anything that reads as clinical guidance.

This mirrors the product rules the DocFit directory already follows (no
ratings, no "best match" claims, insurance never stated as verified) and makes
them enforceable instead of aspirational.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..schemas import AgentAnswer, AnswerSegment, Citation

# Language the directory cannot support. Ranking and quality claims need data
# we do not have; clinical language is out of scope entirely.
BANNED_CLAIMS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("superlative", re.compile(
        r"\b(best|top|finest|leading|premier|highest[- ]rated|most (qualified|experienced|trusted)|"
        r"#\s?1|number one|world[- ]class|renowned|excellent|outstanding)\b", re.I)),
    ("ranking", re.compile(
        r"\b(ranked|rated \d|\d(\.\d)? stars?|five[- ]star|top[- ]\d+|better than|"
        r"superior to|the right (doctor|choice) for you)\b", re.I)),
    ("quality_judgement", re.compile(
        r"\b(highly recommend|I recommend|you should see|your best (option|bet)|"
        r"ideal for you|perfect for|great (doctor|choice))\b", re.I)),
    ("coverage_guarantee", re.compile(
        r"\b((is|are) (in[- ]network|covered)|accepts your insurance|your insurance will cover|"
        r"covered by your plan|guaranteed to (accept|take))\b", re.I)),
    ("clinical_guidance", re.compile(
        r"\b(you (likely |probably )?have|this (is|sounds like) (a|an)?\s*\w+itis|"
        r"you should (take|try|start|stop)|symptoms? (suggest|indicate)|"
        r"this condition|your diagnosis)\b", re.I)),
)

# A segment that names a provider makes a factual claim about a record.
_NPI = re.compile(r"\b\d{10}\b")
_PROVIDER_SHAPE = re.compile(
    r"\b(dr\.?|doctor|clinic|medical|health|center|centre|associates|group|hospital|"
    r"practice|pllc|inc\.?|llc|md|do|np|pa)\b", re.I
)


@dataclass
class GroundingReport:
    passed: bool
    uncited_segments: list[int] = field(default_factory=list)
    unresolvable_citations: list[Citation] = field(default_factory=list)
    stripped_claims: list[tuple[int, str, str]] = field(default_factory=list)
    repaired: bool = False

    @property
    def citation_precision(self) -> float:
        """Share of citations that resolved to a record a tool actually returned."""
        total = len(self.unresolvable_citations)
        return 1.0 if total == 0 else 0.0

    def summary(self) -> str:
        if self.passed:
            return "grounded"
        bits = []
        if self.uncited_segments:
            bits.append(f"{len(self.uncited_segments)} uncited claim(s)")
        if self.unresolvable_citations:
            bits.append(f"{len(self.unresolvable_citations)} unresolvable citation(s)")
        if self.stripped_claims:
            bits.append(f"{len(self.stripped_claims)} banned claim(s)")
        return "; ".join(bits)


class GroundingGuardrail:
    def __init__(self, strict: bool = True) -> None:
        # strict=True fails the answer; strict=False repairs it by removing the
        # offending segments. The API runs strict in CI and repair in production,
        # because a degraded answer beats a 500 for the user -- but a degraded
        # answer must never silently pass an eval.
        self.strict = strict

    def check(self, answer: AgentAnswer, known_npis: set[str]) -> GroundingReport:
        report = GroundingReport(passed=True)

        for i, segment in enumerate(answer.segments):
            for claim_type, pattern in BANNED_CLAIMS:
                match = pattern.search(segment.text)
                if match:
                    report.stripped_claims.append((i, claim_type, match.group(0)))
                    report.passed = False

            for citation in segment.citations:
                if citation.record_id not in known_npis:
                    report.unresolvable_citations.append(citation)
                    report.passed = False

            if self._asserts_about_a_provider(segment) and not segment.citations:
                report.uncited_segments.append(i)
                report.passed = False

        return report

    @staticmethod
    def _asserts_about_a_provider(segment: AnswerSegment) -> bool:
        """Does this segment say something about a specific record?

        A deterministic producer knows the answer and declares it, so we take
        the declaration. Only model-written text (asserts_record left None) is
        inspected heuristically -- guessing about text we generated ourselves
        was a false-positive factory: a lead sentence reading "...within 25
        miles of Long Beach" tripped the proper-noun check on the city name and
        got stripped as an uncited claim.

        The heuristic still errs toward 'yes' for model output. A false positive
        costs one citation on a connective sentence; a false negative lets an
        uncited claim reach the user, which is the failure that matters.
        """
        if segment.asserts_record is not None:
            return segment.asserts_record

        text = segment.text
        if _NPI.search(text):
            return True
        if not _PROVIDER_SHAPE.search(text):
            return False
        # Proper-noun run of two or more capitalised words suggests a name.
        return bool(re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+", text))

    def repair(self, answer: AgentAnswer, report: GroundingReport) -> AgentAnswer:
        """Drop what could not be grounded rather than rewriting it.

        Rewriting would mean asking a model to fix a model's error, which is how
        you get a confident second draft of the same fabrication.
        """
        if report.passed:
            return answer

        bad_indices = set(report.uncited_segments) | {i for i, _, _ in report.stripped_claims}
        unresolvable = {c.record_id for c in report.unresolvable_citations}

        kept: list[AnswerSegment] = []
        for i, segment in enumerate(answer.segments):
            if i in bad_indices:
                continue
            citations = [c for c in segment.citations if c.record_id not in unresolvable]
            if segment.citations and not citations:
                continue
            kept.append(AnswerSegment(text=segment.text, citations=citations))

        if not kept:
            kept = [AnswerSegment(text=(
                "I found matching providers but could not produce a summary I can stand "
                "behind. The results below come straight from the directory records."
            ))]

        repaired = answer.model_copy(update={"segments": kept})
        report.repaired = True
        return repaired
