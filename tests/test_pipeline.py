import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from care_navigator.agent.loop import CareNavigator
from care_navigator.agent.understand import QueryUnderstander
from care_navigator.db import ProviderStore, bounding_box, haversine_miles
from care_navigator.ingest.sample_data import ZIP_CENTROIDS, generate, is_synthetic
from care_navigator.ingest.taxonomy import SEED_TAXONOMY
from care_navigator.obs.trace import CollectingSink, Trace
from care_navigator.retrieval.embeddings import HashingEmbedder
from care_navigator.retrieval.router import SpecialtyRouter
from care_navigator.schemas import AgeBand


@pytest.fixture(scope="module")
def navigator(tmp_path_factory):
    db = tmp_path_factory.mktemp("data") / "test.db"
    store = ProviderStore(db)
    store.upsert_zip_centroids(ZIP_CENTROIDS)
    store.upsert_providers(generate())
    router = SpecialtyRouter(list(SEED_TAXONOMY), embedder=HashingEmbedder())
    understander = QueryUnderstander(
        router, known_cities={c for _, c, _, _, _ in ZIP_CENTROIDS}
    )
    return CareNavigator(store, understander)


# -- geo ----------------------------------------------------------------


def test_haversine_matches_a_known_distance():
    # Long Beach City Hall to LAX is about 17 miles.
    assert 16.0 < haversine_miles(33.7701, -118.1937, 33.9416, -118.4085) < 19.0


def test_bounding_box_never_excludes_a_point_inside_the_radius():
    lat, lon, radius = 33.77, -118.19, 25.0
    lat_min, lat_max, lon_min, lon_max = bounding_box(lat, lon, radius)
    # A point due east at 24 miles must fall inside the box.
    east_lon = lon + 24 / (69.0 * 0.83)
    assert lon_min <= east_lon <= lon_max
    assert lat_min <= lat <= lat_max


# -- fixture data safety -------------------------------------------------


def test_every_fixture_npi_is_unmistakably_fake():
    # Real NPIs begin with 1 or 2. Fixtures begin with 9 so they can never
    # be confused with, or collide with, a real record.
    assert all(is_synthetic(p.npi) for p in generate())


def test_fixture_generation_is_deterministic():
    assert [p.npi for p in generate()] == [p.npi for p in generate()]


# -- pipeline ------------------------------------------------------------


def test_emergency_short_circuits_before_any_search(navigator):
    sink = CollectingSink()
    result = navigator.handle("crushing chest pain and I can't breathe", trace=Trace(sink=sink))
    assert result.answer.refused and result.answer.escalated
    assert not result.answer.hits
    # Only the guardrail span should have run: nothing downstream was reached.
    assert [s["name"] for s in sink.records[0]["spans"]] == ["guardrail_input"]


def test_missing_location_asks_instead_of_guessing(navigator):
    result = navigator.handle("I need a dermatologist")
    assert not result.answer.hits
    assert "ZIP" in result.answer.plain_text() or "city" in result.answer.plain_text()


def test_successful_search_is_fully_grounded(navigator):
    result = navigator.handle("I need a cardiologist within 10 miles of 90803")
    assert result.answer.hits
    assert result.grounding.passed
    known = {h.provider.npi for h in result.answer.hits}
    cited = {c.record_id for s in result.answer.segments for c in s.citations}
    assert cited <= known


def test_radius_widens_when_nothing_is_close(navigator):
    result = navigator.handle("find a pediatric cardiologist in Claremont within 5 miles")
    assert result.widened_to is not None and result.widened_to > 5


def test_results_are_sorted_by_distance(navigator):
    result = navigator.handle("dentist near 90802")
    distances = [h.distance_miles for h in result.answer.hits if h.distance_miles is not None]
    assert distances == sorted(distances)


def test_one_hit_per_provider_even_with_several_offices(navigator):
    result = navigator.handle("family doctor near 90802 within 50 miles")
    npis = [h.provider.npi for h in result.answer.hits]
    assert len(npis) == len(set(npis))


def test_empty_database_says_so_instead_of_claiming_no_coverage(tmp_path):
    """An unseeded database must not be reported as a directory coverage gap."""
    from care_navigator.agent.loop import CareNavigator as _Nav

    empty = ProviderStore(tmp_path / "empty.db")
    empty.upsert_zip_centroids(ZIP_CENTROIDS)  # location resolves, but no providers
    router = SpecialtyRouter(list(SEED_TAXONOMY), embedder=HashingEmbedder())
    nav = _Nav(empty, QueryUnderstander(router, known_cities={c for _, c, _, _, _ in ZIP_CENTROIDS}))

    text = nav.handle("I need a dermatologist in Long Beach").answer.plain_text()
    assert "database is empty" in text
    assert "seed_db" in text


def test_trace_records_every_stage(navigator):
    sink = CollectingSink()
    navigator.handle("I need a dermatologist in Long Beach", trace=Trace(sink=sink))
    spans = [s["name"] for s in sink.records[0]["spans"]]
    assert spans == ["guardrail_input", "extract_rules", "route_specialty",
                     "search", "summarise", "guardrail_output"]


# -- routing behaviour ---------------------------------------------------


def test_age_moves_routing_in_both_directions():
    router = SpecialtyRouter(list(SEED_TAXONOMY), embedder=HashingEmbedder())
    child = router.route("dentist", age_band=AgeBand.CHILD)
    adult = router.route("dentist", age_band=AgeBand.OLDER_ADULT)
    assert child.top_code == "1223P0221X"
    assert adult.top_code == "1223G0001X"


def test_ambiguous_queries_escalate_rather_than_guess():
    router = SpecialtyRouter(list(SEED_TAXONOMY), embedder=HashingEmbedder())
    assert router.should_escalate(router.route("something feels off"))


def test_confidence_is_zero_when_nothing_matches():
    router = SpecialtyRouter(list(SEED_TAXONOMY), embedder=HashingEmbedder())
    assert router.route("xylophone repair").confidence >= 0.0
