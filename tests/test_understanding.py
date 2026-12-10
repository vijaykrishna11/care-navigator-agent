import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from care_navigator.agent.understand import QueryUnderstander, _validate_shape
from care_navigator.ingest.sample_data import ZIP_CENTROIDS
from care_navigator.ingest.taxonomy import SEED_TAXONOMY
from care_navigator.retrieval.embeddings import HashingEmbedder
from care_navigator.retrieval.router import SpecialtyRouter
from care_navigator.schemas import AgeBand, SortOrder

U = QueryUnderstander(
    SpecialtyRouter(list(SEED_TAXONOMY), embedder=HashingEmbedder()),
    known_cities={c for _, c, _, _, _ in ZIP_CENTROIDS},
)


@pytest.mark.parametrize("text,expected", [
    ("my 7 year old", AgeBand.CHILD),
    ("my 18 month old", AgeBand.INFANT),
    ("my 1 year old", AgeBand.INFANT),
    ("my 15 year old", AgeBand.ADOLESCENT),
    ("my 40 year old brother", AgeBand.ADULT),
    ("my 72 year old mother", AgeBand.OLDER_ADULT),
    ("my newborn", AgeBand.INFANT),
    ("for my mom", AgeBand.OLDER_ADULT),
    ("a dermatologist", AgeBand.UNKNOWN),
])
def test_age_band_extraction(text, expected):
    assert U.extract_age_band(text) is expected


def test_zip_is_extracted_and_city_resolved():
    location = U.extract_location("dermatologist near 90803 please")
    assert location.zip_code == "90803"

    location = U.extract_location("somewhere in Long Beach")
    assert location.city == "Long Beach"


def test_no_location_means_none_not_a_guess():
    assert U.extract_location("I need a dermatologist") is None


def test_longest_city_name_wins():
    assert U.extract_location("near Long Beach").city == "Long Beach"


@pytest.mark.parametrize("text,expected", [
    ("within 5 miles", 5),
    ("within 10 miles", 10),
    ("within 15 miles", 10),   # snapped to nearest supported value
    ("within 40 miles", 50),
    ("no radius given", 25),
])
def test_radius_snaps_to_supported_values(text, expected):
    assert U.extract_radius(text) == expected


def test_payer_extraction():
    assert U.extract_payer("who takes Medi-Cal") == "Medi-Cal"
    assert U.extract_payer("no insurance named") is None


def test_sort_order_follows_the_request():
    assert U.understand("dentists near 90802 listed alphabetically").query.sort is SortOrder.NAME
    assert U.understand("dentists near 90802").query.sort is SortOrder.DISTANCE


# -- the repair loop's validator ----------------------------------------


def test_validator_rejects_a_non_object():
    with pytest.raises(ValueError):
        _validate_shape(["not", "an", "object"])


def test_validator_rejects_an_unsupported_radius():
    with pytest.raises(ValueError):
        _validate_shape({"radius_miles": 17})


def test_validator_rejects_an_unknown_age_band():
    with pytest.raises(ValueError):
        _validate_shape({"age_band": "geriatric"})


def test_validator_accepts_a_well_formed_object():
    _validate_shape({"radius_miles": 25, "age_band": "child", "location": None})
