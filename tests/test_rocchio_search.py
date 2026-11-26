"""S3's arithmetic, on a four-vector index where the right answer is visible.

Unit vectors along the axes, so "move the query toward b and away from a"
has an answer that can be read off rather than inferred from a score.
"""

from __future__ import annotations

import numpy as np
import pytest

from shoesearch.retrieval.rocchio import (
    DEFAULT_BETA,
    DEFAULT_GAMMA,
    RelevanceQuery,
    RocchioSearcher,
    centroid,
    rocchio,
)
from shoesearch.retrieval.search import ImageIndex


def index() -> ImageIndex:
    return ImageIndex(np.eye(4, dtype=np.float32), ["a", "b", "c", "d"], model="test")


def test_no_feedback_leaves_the_query_exactly_where_it_was() -> None:
    """Turn one has nothing judged yet. That is the normal state, not an
    error, and S3 must be a no-op there rather than a special case callers
    have to remember to avoid."""
    idx = index()
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert np.allclose(rocchio(idx, RelevanceQuery(query)), query)


def test_a_disliked_item_tilts_the_query_away_from_itself() -> None:
    idx = index()
    query = np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32)
    moved = rocchio(idx, RelevanceQuery(query, disliked=["a"]), beta=0.0, gamma=0.5)
    assert moved[0] < query[0]
    assert moved[1] > query[1]


def test_subtracting_a_parallel_dislike_changes_nothing_at_all() -> None:
    """A real limitation, not a quirk. Subtraction can only shorten a vector
    parallel to the query, and the result is re-normalised, so the direction
    survives untouched: when everything shown is alike, the negative term has
    no purchase. It is part of why negative-only scored no better than simply
    dropping the rejected shoes (D45).
    """
    idx = index()
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    moved = rocchio(idx, RelevanceQuery(query, disliked=["a"]), beta=0.0, gamma=0.5)
    assert np.allclose(moved, query)


def test_a_liked_item_pulls_the_query_toward_itself() -> None:
    idx = index()
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    moved = rocchio(idx, RelevanceQuery(query, liked=["b"]), beta=0.75, gamma=0.0)
    assert moved[1] > 0.0


def test_the_moved_query_is_a_unit_vector() -> None:
    """The index assumes unit rows; an unnormalised query would silently
    change what cosine similarity means."""
    idx = index()
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    moved = rocchio(idx, RelevanceQuery(query, liked=["b"], disliked=["a"]))
    assert float(np.linalg.norm(moved)) == pytest.approx(1.0, abs=1e-6)


def test_several_liked_items_are_averaged_not_summed() -> None:
    """Summing would make the positive term grow with how much the shopper
    has looked at, so a long session would drift toward liking everything."""
    idx = index()
    assert np.allclose(centroid(idx, ["b", "c"]), [0.0, 0.5, 0.5, 0.0])


def test_an_item_missing_from_the_index_is_skipped_not_fatal() -> None:
    """A session can outlive the index it was started against."""
    idx = index()
    assert np.allclose(centroid(idx, ["b", "ghost"]), [0.0, 1.0, 0.0, 0.0])
    assert centroid(idx, ["ghost"]) is None


def test_feedback_about_items_the_index_lost_leaves_the_query_alone() -> None:
    idx = index()
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    moved = rocchio(idx, RelevanceQuery(query, liked=["ghost"], disliked=["phantom"]))
    assert np.allclose(moved, query)


def test_a_negative_weight_is_refused() -> None:
    idx = index()
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match="non-negative"):
        rocchio(idx, RelevanceQuery(query, liked=["b"]), beta=-1.0)


def test_an_exact_cancellation_says_where_it_came_from() -> None:
    idx = index()
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match="Rocchio cancelled"):
        rocchio(idx, RelevanceQuery(query, disliked=["a"]), beta=0.0, gamma=1.0)


def test_the_rejected_shoe_does_not_come_back_in_the_results() -> None:
    """The subtraction pushes away from it but does not guarantee it falls
    out of the top ten, and re-showing a shoe the shopper just rejected is
    the one outcome that makes the feature look broken."""
    searcher = RocchioSearcher(index())
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    result = searcher.search(RelevanceQuery(query, disliked=["a"]), top_k=4)
    assert "a" not in result.item_ids


def test_keeping_the_rejected_shoe_is_possible_because_the_probe_measured_both() -> None:
    searcher = RocchioSearcher(index())
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    result = searcher.search(
        RelevanceQuery(query, disliked=["a"]), top_k=4, exclude_disliked=False
    )
    assert "a" in result.item_ids


def test_the_result_is_labelled_s3_so_a_trace_can_tell_the_strategies_apart() -> None:
    searcher = RocchioSearcher(index())
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    result = searcher.search(RelevanceQuery(query, liked=["b"]), top_k=2)
    assert result.strategy == "s3_rocchio"


def test_the_shipped_weights_are_the_ones_the_probe_tuned() -> None:
    """D45's numbers were measured at these values. A default that drifted
    from them would make the decision log quote a configuration that no
    longer exists."""
    assert (DEFAULT_BETA, DEFAULT_GAMMA) == (0.75, 0.5)
    searcher = RocchioSearcher(index())
    assert (searcher.beta, searcher.gamma) == (DEFAULT_BETA, DEFAULT_GAMMA)
