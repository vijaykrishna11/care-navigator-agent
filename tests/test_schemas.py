import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from care_navigator.schemas import (
    AgeBand,
    AgentAnswer,
    AnswerSegment,
    CareQuery,
    Location,
    RefusalReason,
    TaxonomyMatch,
)


def test_taxonomy_code_is_normalised():
    assert TaxonomyMatch(code="207nd0900x", display="x", score=1.0, rank=1).code == "207ND0900X"


@pytest.mark.parametrize("bad", ["123", "207ND0900XX", "207-D0900X"])
def test_malformed_taxonomy_codes_are_rejected(bad):
    with pytest.raises(ValidationError):
        TaxonomyMatch(code=bad, display="x", score=1.0, rank=1)


def test_location_requires_zip_or_city():
    with pytest.raises(ValidationError):
        Location(raw="somewhere")


def test_zip_must_be_five_digits():
    with pytest.raises(ValidationError):
        Location(raw="9080", zip_code="9080")


def test_care_query_forbids_unknown_fields():
    # extra="forbid" is what stops a model inventing a field we then ignore.
    with pytest.raises(ValidationError):
        CareQuery(original_text="x", urgency="high")


def test_care_query_reports_what_is_missing():
    query = CareQuery(original_text="I need a doctor")
    assert not query.is_answerable
    assert set(query.missing_fields()) == {"specialty", "location"}


def test_radius_is_restricted_to_the_supported_set():
    with pytest.raises(ValidationError):
        CareQuery(original_text="x", radius_miles=17)


def test_age_band_knows_which_bands_are_paediatric():
    assert AgeBand.CHILD.is_paediatric
    assert AgeBand.INFANT.is_paediatric
    assert not AgeBand.ADULT.is_paediatric
    assert not AgeBand.UNKNOWN.is_paediatric


def test_a_refusal_must_carry_a_reason():
    with pytest.raises(ValidationError):
        AgentAnswer(segments=[AnswerSegment(text="no")], refused=True)


def test_escalation_is_only_for_emergencies():
    with pytest.raises(ValidationError):
        AgentAnswer(
            segments=[AnswerSegment(text="no")],
            refused=True,
            refusal_reason=RefusalReason.DOSAGE,
            escalated=True,
        )
