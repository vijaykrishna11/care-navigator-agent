import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from care_navigator.retrieval.bm25 import build_index, tokenize
from care_navigator.retrieval.embeddings import HashingEmbedder, cosine, l2_normalize
from care_navigator.retrieval.fusion import reciprocal_rank_fusion


def test_tokenize_drops_stopwords_and_bare_digits():
    # "my", "has" and "a" are stopwords; "7" is a bare digit. Ages must not
    # survive tokenisation, or they match the digits inside taxonomy codes.
    assert tokenize("My 7 year old has a rash") == ["year", "old", "rash"]


def test_bm25_ranks_exact_term_match_first():
    index = build_index({"a": "cardiology heart", "b": "dermatology skin"})
    assert index.search("heart")[0][0] == "a"


def test_bm25_returns_nothing_for_unknown_terms():
    index = build_index({"a": "cardiology heart"})
    assert index.search("xylophone") == []


def test_bm25_idf_never_negative():
    # A term in every document must not push documents down.
    index = build_index({f"d{i}": "common term" for i in range(10)})
    assert index._idf("common") >= 0.0


def test_rrf_rewards_agreement_between_retrievers():
    fused = reciprocal_rank_fusion({"bm25": ["a", "b"], "dense": ["a", "c"]})
    assert fused[0].doc_id == "a"
    assert fused[0].contributions == {"bm25": 1, "dense": 1}


def test_rrf_does_not_penalise_absence():
    # 'b' appears only in one list; it should still rank, just lower.
    fused = reciprocal_rank_fusion({"bm25": ["a", "b"], "dense": ["a"]})
    assert [f.doc_id for f in fused] == ["a", "b"]


def test_rrf_handles_empty_input():
    assert reciprocal_rank_fusion({}) == []


def test_hashing_embedder_is_deterministic():
    e = HashingEmbedder()
    assert e.embed(["skin rash"]) == e.embed(["skin rash"])


def test_hashing_embedder_matches_morphological_variants():
    e = HashingEmbedder()
    child, children, heart = e.embed(["child", "children", "cardiology"])
    assert cosine(child, children) > cosine(child, heart)


def test_l2_normalize_handles_zero_vector():
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]
