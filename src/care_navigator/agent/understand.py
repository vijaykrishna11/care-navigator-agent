"""Free text to a validated CareQuery.

Same cascade as the router: deterministic extraction first, model only for what
it cannot resolve. ZIP codes, ages and radius phrases are regular languages --
spending a model call on them would be slower, costlier and *less* reliable
than a regex, because a model can hallucinate a ZIP code and a regex cannot.

The LLM path exists for the genuinely hard part: a location expressed as
something other than a ZIP or a known city name, and a specialty the retriever
could not confidently route.

The repair loop is the important bit of engineering here. When the model
returns something that fails `CareQuery` validation, it is shown its own output
and the validation error, and asked again -- up to `max_repairs`. Every repair
is counted and traced, because a rising repair rate is an early signal that a
prompt or a model change has regressed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from ..llm.client import LLMClient, LLMError, MalformedJSON
from ..obs.trace import Trace
from ..retrieval.router import RoutingResult, SpecialtyRouter
from ..schemas import AgeBand, CareQuery, Location, SortOrder

_ZIP = re.compile(r"\b(\d{5})(?:-\d{4})?\b")
_RADIUS = re.compile(r"\b(?:within|in|inside|under)\s+(\d{1,3})\s*(?:mi|mile|miles)\b", re.I)
_AGE_YEARS = re.compile(r"\b(\d{1,3})[\s-]*(?:year|yr|y)[\s-]*old\b", re.I)
_AGE_MONTHS = re.compile(r"\b(\d{1,2})[\s-]*month[\s-]*old\b", re.I)

_AGE_WORDS: tuple[tuple[re.Pattern[str], AgeBand], ...] = (
    (re.compile(r"\b(newborn|infant|baby|my\s+\d+[\s-]*month)\b", re.I), AgeBand.INFANT),
    (re.compile(r"\b(toddler|my (son|daughter|kid|child)|my kids?|preschool)\b", re.I), AgeBand.CHILD),
    (re.compile(r"\b(teen(ager)?|adolescent|high school)\b", re.I), AgeBand.ADOLESCENT),
    (re.compile(r"\b(my (mom|mother|dad|father|grandmother|grandfather)|elderly|senior|medicare)\b", re.I),
     AgeBand.OLDER_ADULT),
)

_PAYERS = (
    "medi-cal", "medicaid", "medicare", "blue cross", "blue shield", "anthem",
    "kaiser", "aetna", "cigna", "united healthcare", "unitedhealthcare", "humana",
    "molina", "health net", "tricare", "covered california", "ppo", "hmo",
)

# "alphabetical" needs the optional -ly: \b after "alphabetical" does not
# match inside "alphabetically", which is the form people actually type.
_SORT_BY_NAME = re.compile(r"\b(alphabetical(ly)?|by name|a to z|a-z)\b", re.I)

SYSTEM_PROMPT = """You convert a person's plain-language request for healthcare into a structured query.

Rules you must follow:
- Output a single JSON object. No prose, no markdown fence.
- Never invent a location. If the person did not state one, set "location" to null.
- Never invent a ZIP code. Only fill "zip_code" if the person wrote five digits.
- "radius_miles" must be exactly one of 5, 10, 25, 50. Default 25.
- "age_band" is one of: infant, child, adolescent, adult, older_adult, unknown.
- "payer" is the insurance plan name only if the person named one, else null.
- You do NOT choose medical specialties. Leave "specialty_hint" as a short phrase
  describing the kind of care in the person's own words.
- Never provide medical advice, a diagnosis, or an opinion about urgency.

JSON shape:
{"location": {"raw": str, "zip_code": str|null, "city": str|null, "state": str|null} | null,
 "radius_miles": int, "payer": str|null, "age_band": str, "specialty_hint": str}"""


@dataclass
class Understanding:
    query: CareQuery
    routing: RoutingResult
    repairs: int = 0
    used_llm: bool = False
    notes: list[str] = field(default_factory=list)


class QueryUnderstander:
    def __init__(
        self,
        router: SpecialtyRouter,
        known_cities: set[str] | None = None,
        llm: LLMClient | None = None,
        max_repairs: int = 2,
    ) -> None:
        self.router = router
        self.known_cities = {c.lower() for c in (known_cities or set())}
        self.llm = llm
        self.max_repairs = max_repairs

    # -- deterministic extraction -----------------------------------------

    def extract_age_band(self, text: str) -> AgeBand:
        months = _AGE_MONTHS.search(text)
        if months:
            return AgeBand.INFANT if int(months.group(1)) < 24 else AgeBand.CHILD

        years = _AGE_YEARS.search(text)
        if years:
            age = int(years.group(1))
            if age < 2:
                return AgeBand.INFANT
            if age < 13:
                return AgeBand.CHILD
            if age < 18:
                return AgeBand.ADOLESCENT
            return AgeBand.OLDER_ADULT if age >= 65 else AgeBand.ADULT

        for pattern, band in _AGE_WORDS:
            if pattern.search(text):
                return band
        return AgeBand.UNKNOWN

    def extract_location(self, text: str) -> Location | None:
        zip_match = _ZIP.search(text)
        zip_code = zip_match.group(1) if zip_match else None

        city = None
        lowered = text.lower()
        # Longest match first, so "Long Beach" wins over a hypothetical "Beach".
        for candidate in sorted(self.known_cities, key=len, reverse=True):
            if re.search(rf"\b{re.escape(candidate)}\b", lowered):
                city = candidate.title()
                break

        if not (zip_code or city):
            return None

        raw = zip_code or city or ""
        return Location(raw=raw, zip_code=zip_code, city=city, state="CA" if city else None)

    @staticmethod
    def extract_radius(text: str) -> int:
        match = _RADIUS.search(text)
        if not match:
            return 25
        requested = int(match.group(1))
        # Snap to the supported set rather than rejecting: a user asking for 15
        # miles means "not very far", and 25 is the nearest honest answer.
        return min((5, 10, 25, 50), key=lambda allowed: abs(allowed - requested))

    @staticmethod
    def extract_payer(text: str) -> str | None:
        lowered = text.lower()
        for payer in _PAYERS:
            if payer in lowered:
                return payer.title()
        return None

    # -- the full pass ----------------------------------------------------

    def understand(self, text: str, trace: Trace | None = None) -> Understanding:
        notes: list[str] = []

        with _span(trace, "extract_rules"):
            age_band = self.extract_age_band(text)
            location = self.extract_location(text)
            radius = self.extract_radius(text)
            payer = self.extract_payer(text)
            sort = SortOrder.NAME if _SORT_BY_NAME.search(text) else SortOrder.DISTANCE

        with _span(trace, "route_specialty") as span:
            routing = self.router.route(text, age_band=age_band)
            if span is not None:
                span.attributes.update(
                    confidence=round(routing.confidence, 3),
                    top=routing.top_code,
                )

        repairs = 0
        used_llm = False
        needs_llm = self.router.should_escalate(routing) or location is None

        if needs_llm and self.llm is not None and self.llm.available:
            with _span(trace, "llm_understand"):
                parsed, repairs = self._llm_pass(text, trace)
            if parsed is not None:
                used_llm = True
                location = location or _location_from(parsed)
                if parsed.get("payer") and not payer:
                    payer = str(parsed["payer"])
                if age_band is AgeBand.UNKNOWN:
                    age_band = _age_from(parsed)
                hint = str(parsed.get("specialty_hint") or "").strip()
                if hint:
                    # Re-route on the model's clarified phrasing, keeping whichever
                    # attempt was more confident. The model rewords; it does not
                    # get to pick the taxonomy code.
                    rerouted = self.router.route(f"{hint} {text}", age_band=age_band)
                    if rerouted.confidence > routing.confidence:
                        routing = rerouted
                        routing.escalated = True
                        notes.append(f"re-routed on model hint: {hint!r}")
        elif needs_llm:
            notes.append("low routing confidence and no LLM configured; using hybrid result as-is")

        query = CareQuery(
            specialties=routing.matches,
            location=location,
            radius_miles=radius,  # type: ignore[arg-type]
            payer=payer,
            age_band=age_band,
            sort=sort,
            original_text=text[:2000],
        )
        return Understanding(query=query, routing=routing, repairs=repairs,
                             used_llm=used_llm, notes=notes)

    def _llm_pass(self, text: str, trace: Trace | None) -> tuple[dict | None, int]:
        """Call the model, validating its output and repairing on failure."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]

        for attempt in range(self.max_repairs + 1):
            try:
                completion = self.llm.complete(messages, trace=trace, json_object=True, max_tokens=300)
                parsed = completion.json()
                _validate_shape(parsed)
                return parsed, attempt
            except (MalformedJSON, ValueError, ValidationError) as exc:
                if attempt >= self.max_repairs:
                    return None, attempt
                raw = getattr(exc, "raw", "")
                messages = messages[:2] + [
                    {"role": "assistant", "content": raw or "(unparseable)"},
                    {"role": "user", "content":
                        f"That did not validate: {exc}. Return only the corrected JSON object."},
                ]
            except LLMError:
                return None, attempt  # the cascade's whole point: carry on without it

        return None, self.max_repairs


def _validate_shape(parsed: object) -> None:
    if not isinstance(parsed, dict):
        raise ValueError(f"expected a JSON object, got {type(parsed).__name__}")
    radius = parsed.get("radius_miles", 25)
    if radius not in (5, 10, 25, 50):
        raise ValueError(f"radius_miles must be one of 5, 10, 25, 50; got {radius!r}")
    band = parsed.get("age_band", "unknown")
    if band not in {b.value for b in AgeBand}:
        raise ValueError(f"age_band {band!r} is not a recognised band")
    location = parsed.get("location")
    if location is not None and not isinstance(location, dict):
        raise ValueError("location must be an object or null")


def _location_from(parsed: dict) -> Location | None:
    raw_location = parsed.get("location")
    if not isinstance(raw_location, dict):
        return None
    try:
        return Location(
            raw=str(raw_location.get("raw") or ""),
            zip_code=raw_location.get("zip_code"),
            city=raw_location.get("city"),
            state=raw_location.get("state"),
        )
    except ValidationError:
        return None  # a model-invented location that will not validate is dropped


def _age_from(parsed: dict) -> AgeBand:
    try:
        return AgeBand(str(parsed.get("age_band", "unknown")))
    except ValueError:
        return AgeBand.UNKNOWN


class _NullSpan:
    def __enter__(self): return None
    def __exit__(self, *exc): return False


def _span(trace: Trace | None, name: str):
    return trace.span(name) if trace is not None else _NullSpan()
