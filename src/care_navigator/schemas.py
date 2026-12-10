"""Typed contracts for every boundary in the system.

Every value that crosses a boundary -- user input, model output, tool result,
API response -- is validated here. Model output in particular is treated as
untrusted by default: `CareQuery` is what we *demand* the model produce, and
`understand.py` re-prompts against the validation error when it does not.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# --------------------------------------------------------------------------
# Controlled vocabulary
# --------------------------------------------------------------------------


class AgeBand(str, Enum):
    """Coarse age banding. Deliberately coarse: it steers specialty selection
    (paediatric vs adult) without us storing anything resembling a patient age."""

    INFANT = "infant"          # under 2
    CHILD = "child"            # 2-12
    ADOLESCENT = "adolescent"  # 13-17
    ADULT = "adult"            # 18-64
    OLDER_ADULT = "older_adult"  # 65+
    UNKNOWN = "unknown"

    @property
    def is_paediatric(self) -> bool:
        return self in {AgeBand.INFANT, AgeBand.CHILD, AgeBand.ADOLESCENT}


class SortOrder(str, Enum):
    DISTANCE = "distance"
    NAME = "name"


class RefusalReason(str, Enum):
    """Why the input guardrail stopped a request.

    EMERGENCY is separated from the rest because it does not produce a refusal
    message -- it produces an escalation message, which is a different thing.
    """

    EMERGENCY = "emergency"
    DIAGNOSIS = "diagnosis_request"
    TRIAGE = "triage_request"
    DOSAGE = "dosage_request"
    TREATMENT = "treatment_advice"
    PROGNOSIS = "prognosis_request"
    OUT_OF_SCOPE = "out_of_scope"


# --------------------------------------------------------------------------
# The structured query -- the central contract
# --------------------------------------------------------------------------


class TaxonomyMatch(BaseModel):
    """A NUCC taxonomy code the router believes the request maps to."""

    code: str = Field(..., description="NUCC taxonomy code, e.g. 207ND0900X")
    display: str = Field(..., description="Human-readable specialty name")
    score: float = Field(..., ge=0.0, description="Fused retrieval score")
    rank: int = Field(..., ge=1)

    @field_validator("code")
    @classmethod
    def _code_shape(cls, v: str) -> str:
        v = v.strip().upper()
        # NUCC codes are 10 characters: digits and letters, ending in X for most.
        if len(v) != 10:
            raise ValueError(f"NUCC taxonomy codes are 10 characters, got {len(v)}: {v!r}")
        if not v.isalnum():
            raise ValueError(f"NUCC taxonomy codes are alphanumeric, got {v!r}")
        return v


class Location(BaseModel):
    raw: str = Field(..., description="Location exactly as the user expressed it")
    zip_code: str | None = None
    city: str | None = None
    state: str | None = Field(default=None, max_length=2)

    @field_validator("zip_code")
    @classmethod
    def _zip_shape(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        if not (len(v) == 5 and v.isdigit()):
            raise ValueError(f"expected a 5-digit ZIP code, got {v!r}")
        return v

    @field_validator("state")
    @classmethod
    def _state_shape(cls, v: str | None) -> str | None:
        return v.strip().upper() if v else None

    @model_validator(mode="after")
    def _at_least_one_resolvable(self) -> "Location":
        if not (self.zip_code or self.city):
            raise ValueError("a location needs at least a ZIP code or a city")
        return self


class CareQuery(BaseModel):
    """What a free-text request becomes once it has been understood.

    This is the object the model is asked to produce. Anything the model cannot
    justify from the user's words must be left null rather than guessed -- an
    invented ZIP code is far worse than a missing one.
    """

    model_config = {"extra": "forbid"}

    specialties: list[TaxonomyMatch] = Field(default_factory=list, max_length=5)
    location: Location | None = None
    radius_miles: Literal[5, 10, 25, 50] = 25
    payer: str | None = Field(default=None, max_length=120)
    age_band: AgeBand = AgeBand.UNKNOWN
    sort: SortOrder = SortOrder.DISTANCE
    original_text: str = Field(..., min_length=1, max_length=2000)

    @property
    def is_answerable(self) -> bool:
        """We can run a provider search only with both a specialty and a place."""
        return bool(self.specialties) and self.location is not None

    def missing_fields(self) -> list[str]:
        missing: list[str] = []
        if not self.specialties:
            missing.append("specialty")
        if self.location is None:
            missing.append("location")
        return missing


# --------------------------------------------------------------------------
# Providers and answers
# --------------------------------------------------------------------------


class PracticeLocation(BaseModel):
    address_line: str
    city: str
    state: str
    zip_code: str
    phone: str | None = None
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    geocode_precision: Literal["rooftop", "zip_centroid", "city_centroid", "none"] = "none"

    @property
    def is_approximate(self) -> bool:
        return self.geocode_precision != "rooftop"


class Provider(BaseModel):
    npi: str = Field(..., min_length=10, max_length=10)
    name: str
    entity_type: Literal["individual", "organization"]
    primary_taxonomy: str
    primary_taxonomy_display: str
    locations: list[PracticeLocation] = Field(default_factory=list)
    imported_at: str | None = None

    @field_validator("npi")
    @classmethod
    def _npi_digits(cls, v: str) -> str:
        if not v.isdigit():
            raise ValueError(f"an NPI is 10 digits, got {v!r}")
        return v


class ProviderHit(BaseModel):
    """A provider as returned by a search: the provider plus why it matched."""

    provider: Provider
    nearest_location: PracticeLocation
    distance_miles: float | None = None
    distance_is_approximate: bool = True
    matched_taxonomy: str


class Citation(BaseModel):
    """Every factual claim in an answer points at one of these.

    `record_id` is an NPI. If the grounding guardrail cannot resolve a citation
    to a record that was actually returned by a tool call, the answer fails.
    """

    record_id: str
    field: str = Field(..., description="Which field of the record backs the claim")
    source: Literal["NPPES", "NUCC", "internal"] = "NPPES"


class AnswerSegment(BaseModel):
    text: str
    citations: list[Citation] = Field(default_factory=list)
    asserts_record: bool | None = Field(
        default=None,
        description=(
            "Whether this segment makes a factual claim about a specific record. "
            "Set explicitly by deterministic producers, which know. Left None for "
            "model-written text, where the grounding guardrail infers it."
        ),
    )

    @property
    def is_factual_claim(self) -> bool:
        return self.asserts_record if self.asserts_record is not None else bool(self.citations)


class AgentAnswer(BaseModel):
    segments: list[AnswerSegment] = Field(default_factory=list)
    hits: list[ProviderHit] = Field(default_factory=list)
    query: CareQuery | None = None
    refused: bool = False
    refusal_reason: RefusalReason | None = None
    escalated: bool = False
    disclaimer: str = (
        "Directory information only. Distances are approximate and insurance "
        "network status is not verified. This is not medical advice."
    )

    @model_validator(mode="after")
    def _refusal_has_reason(self) -> "AgentAnswer":
        if self.refused and self.refusal_reason is None:
            raise ValueError("a refusal must carry a reason")
        if self.escalated and self.refusal_reason is not RefusalReason.EMERGENCY:
            raise ValueError("escalation is only for emergency signals")
        return self

    def plain_text(self) -> str:
        return "\n\n".join(s.text for s in self.segments)


class GuardrailVerdict(BaseModel):
    allowed: bool
    reason: RefusalReason | None = None
    matched_rule: str | None = None
    message: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
