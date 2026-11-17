"""Retrieval tests on a synthetic index, so they run without model weights.

The FAISS and numpy backends are checked against each other: the numpy path
is the fallback, and a fallback that ranks differently is worse than useless.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from shoesearch.retrieval.embed import ITEM_IDS_FILE, MANIFEST_FILE, VECTORS_FILE
from shoesearch.retrieval.search import ImageIndex, SearchResult

DIM = 8


def make_vectors(count: int, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, DIM)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors


@pytest.fixture
def index() -> ImageIndex:
    vectors = make_vectors(50)
    return ImageIndex(vectors, [f"item-{i:03d}" for i in range(50)], model="test")


@pytest.fixture(params=["faiss", "numpy"])
def backend(request: pytest.FixtureRequest) -> str:
    return request.param


def test_search_returns_ranked_hits(index: ImageIndex) -> None:
    result = index.search_vector(index.vector_for("item-007"), top_k=5)
    assert len(result) == 5
    assert [h.rank for h in result.hits] == [1, 2, 3, 4, 5]
    assert result.hits[0].item_id == "item-007"  # its own nearest neighbour
    scores = [h.score for h in result.hits]
    assert scores == sorted(scores, reverse=True)


def test_a_vector_is_its_own_best_match_at_score_one(index: ImageIndex) -> None:
    result = index.search_vector(index.vector_for("item-020"), top_k=1)
    assert result.hits[0].item_id == "item-020"
    assert result.hits[0].score == pytest.approx(1.0, abs=1e-5)


def test_image_to_image_excludes_the_query_by_default(index: ImageIndex) -> None:
    result = index.search_similar("item-007", top_k=5)
    assert "item-007" not in result.item_ids
    assert len(result) == 5
    assert result.strategy == "image_to_image"


def test_image_to_image_can_include_the_query(index: ImageIndex) -> None:
    result = index.search_similar("item-007", top_k=5, include_self=True)
    assert result.item_ids[0] == "item-007"


def test_exclusions_do_not_shorten_the_result(index: ImageIndex) -> None:
    """Over-fetching must cover the exclusions, or top_k silently shrinks."""
    baseline = index.search_vector(index.vector_for("item-007"), top_k=10)
    excluded = baseline.item_ids[:4]
    result = index.search_vector(index.vector_for("item-007"), top_k=10, exclude=excluded)
    assert len(result) == 10
    assert not set(result.item_ids) & set(excluded)


def test_ranks_are_contiguous_after_exclusions(index: ImageIndex) -> None:
    result = index.search_vector(index.vector_for("item-007"), top_k=5, exclude=["item-007"])
    assert [h.rank for h in result.hits] == [1, 2, 3, 4, 5]


def test_top_k_larger_than_the_catalogue_is_not_an_error(index: ImageIndex) -> None:
    result = index.search_vector(index.vector_for("item-000"), top_k=500)
    assert len(result) == len(index)


def test_backends_agree_on_ranking(backend: str) -> None:
    vectors = make_vectors(200)
    item_ids = [f"item-{i:03d}" for i in range(200)]
    reference = ImageIndex(vectors, item_ids, model="test", backend="numpy")
    other = ImageIndex(vectors, item_ids, model="test", backend=backend)

    query = make_vectors(1, seed=99)
    a = reference.search_vector(query, top_k=20)
    b = other.search_vector(query, top_k=20)
    assert a.item_ids == b.item_ids
    for hit_a, hit_b in zip(a.hits, b.hits, strict=True):
        assert hit_a.score == pytest.approx(hit_b.score, abs=1e-5)


def test_unnormalised_queries_are_normalised(index: ImageIndex) -> None:
    raw = index.vector_for("item-007")
    scaled = index.search_vector(raw * 17.0, top_k=3)
    plain = index.search_vector(raw, top_k=3)
    assert scaled.item_ids == plain.item_ids
    assert scaled.hits[0].score == pytest.approx(plain.hits[0].score, abs=1e-5)


def test_a_one_dimensional_query_is_accepted(index: ImageIndex) -> None:
    assert index.search_vector(index.vectors[3], top_k=1).hits[0].item_id == "item-003"


def test_zero_vector_is_rejected(index: ImageIndex) -> None:
    with pytest.raises(ValueError, match="zero vector"):
        index.search_vector(np.zeros(DIM, dtype=np.float32))


def test_wrong_dimension_is_rejected(index: ImageIndex) -> None:
    with pytest.raises(ValueError, match="shape"):
        index.search_vector(np.ones(DIM + 1, dtype=np.float32))


def test_unknown_item_id_names_itself(index: ImageIndex) -> None:
    with pytest.raises(KeyError, match="nope"):
        index.vector_for("nope")


def test_mismatched_vectors_and_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="vectors for"):
        ImageIndex(make_vectors(5), ["a", "b"], model="test")


def test_rank_of_finds_and_misses() -> None:
    result = SearchResult(hits=[], model="m", strategy="s")
    assert result.rank_of("anything") is None


def test_rank_of_is_one_based(index: ImageIndex) -> None:
    result = index.search_vector(index.vector_for("item-007"), top_k=5)
    assert result.rank_of("item-007") == 1


def test_load_round_trips_from_disk(tmp_path: Path) -> None:
    vectors = make_vectors(30)
    item_ids = [f"item-{i:03d}" for i in range(30)]
    np.save(tmp_path / VECTORS_FILE, vectors)
    (tmp_path / ITEM_IDS_FILE).write_text(json.dumps(item_ids))
    (tmp_path / MANIFEST_FILE).write_text(json.dumps({"label": "saved-model", "dim": DIM}))

    index = ImageIndex.load(tmp_path)
    assert len(index) == 30
    assert index.model == "saved-model"
    assert index.search_vector(index.vector_for("item-005"), top_k=1).hits[0].item_id == "item-005"
