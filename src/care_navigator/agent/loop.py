"""The request pipeline.

Called a "loop" by convention, but note what it is not: there is no
free-running plan-act-observe cycle where a model decides what to do next until
it feels finished. The stages are fixed and the model is called at most twice
along the path -- once to help understand an ambiguous query, once to phrase
the summary.

That is a deliberate trade and DECISIONS.md argues it: for a directory lookup,
the space of useful actions is small and known, so an open agent loop buys
nothing and costs latency, money, and a much larger blast radius for prompt
injection. The one genuinely dynamic behaviour -- widening the radius when a
search comes back empty -- is a rule, because it is one.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..db import ProviderStore
from ..guardrails.clinical import ClinicalGuardrail
from ..guardrails.grounding import GroundingGuardrail, GroundingReport
from ..llm.client import LLMClient, LLMError
from ..obs.trace import Trace
from ..schemas import AgentAnswer, AnswerSegment, Citation, ProviderHit, RefusalReason
from .tools import ToolSession
from .understand import QueryUnderstander

SUMMARY_SYSTEM = """You write one short paragraph introducing healthcare provider search results.

Hard rules:
- State only what the records say. Never add detail that is not in them.
- Never rank, rate, recommend, or call any provider best, top, or ideal.
- Never say a provider accepts or is in-network with any insurance.
- Never give medical advice, a diagnosis, or an opinion on urgency.
- Mention that distances are approximate.
- Two sentences maximum. No lists -- the results are listed separately."""


@dataclass
class PipelineResult:
    answer: AgentAnswer
    trace_record: dict
    grounding: GroundingReport | None = None
    widened_to: int | None = None


class CareNavigator:
    def __init__(
        self,
        store: ProviderStore,
        understander: QueryUnderstander,
        clinical: ClinicalGuardrail | None = None,
        grounding: GroundingGuardrail | None = None,
        llm: LLMClient | None = None,
        strict_grounding: bool = False,
    ) -> None:
        self.store = store
        self.understander = understander
        self.clinical = clinical or ClinicalGuardrail()
        self.grounding = grounding or GroundingGuardrail(strict=strict_grounding)
        self.llm = llm

    def handle(self, text: str, trace: Trace | None = None) -> PipelineResult:
        trace = trace or Trace()
        trace.set(query_length=len(text))

        # -- 1. Input guardrail. Nothing runs before this. -----------------
        with trace.span("guardrail_input") as span:
            verdict = self.clinical.check(text)
            span.attributes.update(allowed=verdict.allowed, rule=verdict.matched_rule)

        if not verdict.allowed:
            is_emergency = verdict.reason is RefusalReason.EMERGENCY
            answer = AgentAnswer(
                segments=[AnswerSegment(text=verdict.message or "")],
                refused=True,
                refusal_reason=verdict.reason,
                escalated=is_emergency,
            )
            trace.set(refused=True, refusal_reason=verdict.reason.value, rule=verdict.matched_rule)
            return PipelineResult(answer=answer, trace_record=trace.finish())

        # -- 2. Understand -------------------------------------------------
        understanding = self.understander.understand(text, trace=trace)
        query = understanding.query
        trace.set(
            routed_to=query.specialties[0].code if query.specialties else None,
            routing_confidence=round(understanding.routing.confidence, 3),
            used_llm=understanding.used_llm,
            repairs=understanding.repairs,
        )

        if not query.is_answerable:
            missing = query.missing_fields()
            answer = AgentAnswer(
                segments=[AnswerSegment(text=_ask_for(missing))],
                query=query,
            )
            trace.set(incomplete=missing)
            return PipelineResult(answer=answer, trace_record=trace.finish())

        # -- 3. Retrieve ---------------------------------------------------
        session = ToolSession(store=self.store)
        widened_to: int | None = None

        with trace.span("search") as span:
            hits = session.search_providers(query)
            if not hits:
                hits, widened_to = session.widen_search(query)
            span.attributes.update(results=len(hits), widened_to=widened_to)

        if not hits:
            # Separate "nothing nearby" from "the database is empty". They look
            # identical to a user and mean completely different things: the first
            # is a coverage limit, the second means the service was never seeded
            # and every query will fail the same way.
            if self.store.count() == 0:
                message = (
                    "The provider database is empty, so no search can return anything. "
                    "This is a setup problem rather than a result: run "
                    "`python scripts/seed_db.py` to load the fixture corpus, or point "
                    "DB_PATH at a database that has been seeded."
                )
            else:
                message = (
                    f"I could not find any {query.specialties[0].display} providers within "
                    f"50 miles of {query.location.raw} in this directory. The directory does "
                    f"not cover every provider, so this is a gap in my data rather than a "
                    f"statement about what exists."
                )
            answer = AgentAnswer(segments=[AnswerSegment(text=message)], query=query)
            trace.set(results=0)
            return PipelineResult(answer=answer, trace_record=trace.finish(), widened_to=widened_to)

        # -- 4. Summarise --------------------------------------------------
        with trace.span("summarise") as span:
            segments = self._summarise(query, hits, widened_to, trace)
            span.attributes.update(segments=len(segments), llm=bool(self.llm and self.llm.available))

        answer = AgentAnswer(segments=segments, hits=hits, query=query)

        # -- 5. Output guardrail -------------------------------------------
        with trace.span("guardrail_output") as span:
            report = self.grounding.check(answer, session.seen_npis)
            if not report.passed:
                answer = self.grounding.repair(answer, report)
            span.attributes.update(
                passed=report.passed,
                repaired=report.repaired,
                detail=report.summary(),
            )

        trace.set(results=len(hits), grounded=report.passed, tool_calls=len(session.calls))
        return PipelineResult(
            answer=answer,
            trace_record=trace.finish(),
            grounding=report,
            widened_to=widened_to,
        )

    # -- summarisation ------------------------------------------------------

    def _summarise(
        self,
        query,
        hits: list[ProviderHit],
        widened_to: int | None,
        trace: Trace,
    ) -> list[AnswerSegment]:
        deterministic = self._template_summary(query, hits, widened_to)

        if not (self.llm and self.llm.available):
            return deterministic

        records = "\n".join(
            f"- {h.provider.name} ({h.provider.primary_taxonomy_display}), "
            f"{h.nearest_location.city}, about {h.distance_miles} miles"
            for h in hits[:5]
        )
        try:
            completion = self.llm.complete(
                [
                    {"role": "system", "content": SUMMARY_SYSTEM},
                    {"role": "user", "content":
                        f"Request: {query.original_text}\n\nRecords found:\n{records}"},
                ],
                trace=trace,
                max_tokens=160,
            )
        except LLMError:
            return deterministic  # a summary is a nicety; the results are the answer

        return [
            AnswerSegment(text=completion.text.strip()),
            *deterministic[1:],
        ] if completion.text.strip() else deterministic

    @staticmethod
    def _template_summary(query, hits: list[ProviderHit], widened_to: int | None) -> list[AnswerSegment]:
        """The no-LLM path. Every claim here is assembled from record fields, so
        it is grounded by construction rather than by inspection."""
        specialty = query.specialties[0].display
        lead = (
            f"Found {len(hits)} {specialty} provider(s) within {widened_to or query.radius_miles} "
            f"miles of {query.location.raw}. Distances are approximate."
        )
        if widened_to:
            lead += (
                f" Nothing matched within {query.radius_miles} miles, so this is the "
                f"{widened_to}-mile result."
            )

        segments = [AnswerSegment(text=lead, asserts_record=False)]
        for hit in hits[:5]:
            location = hit.nearest_location
            text = (
                f"{hit.provider.name} - {hit.provider.primary_taxonomy_display}, "
                f"{location.address_line}, {location.city} {location.zip_code}"
            )
            if hit.distance_miles is not None:
                text += f", about {hit.distance_miles} miles away"
            if location.phone:
                text += f", {location.phone}"
            if location.is_approximate:
                text += " (location approximate)"
            segments.append(
                AnswerSegment(
                    text=text,
                    asserts_record=True,
                    citations=[
                        Citation(record_id=hit.provider.npi, field="name"),
                        Citation(record_id=hit.provider.npi, field="practice_location"),
                    ],
                )
            )
        return segments


def _ask_for(missing: list[str]) -> str:
    if missing == ["location"]:
        return "I can look that up -- which city or ZIP code should I search near?"
    if missing == ["specialty"]:
        return "I can search by location, but I need to know what kind of care you're after."
    return "I need two things to search: what kind of care you need, and the city or ZIP code."
