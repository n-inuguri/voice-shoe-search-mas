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


# --- labelling the page, which is what removed the capture prerequisite -----


ROWS = {
    "zip": {"closure": "Zipper"},
    "pull": {"closure": "Pull-on"},
    "both": {"closure": "Pull-on;Zipper"},
    "blank": {"closure": None},
    "lace": {"closure": "Lace up"},
}


def test_a_semicolon_joined_row_is_several_values() -> None:
    """SQLite rows store 'Men;Women' as one string; tests and the eval set
    pass lists. Both reach this code."""
    from shoesearch.retrieval.rocchio import slot_values

    assert slot_values(ROWS["both"], "closure") == ["Pull-on", "Zipper"]
    assert slot_values({"closure": ["Zipper"]}, "closure") == ["Zipper"]
    assert slot_values(ROWS["blank"], "closure") == []
    assert slot_values(None, "closure") == []


def test_the_blunt_rule_dislikes_everything_that_fails_the_request() -> None:
    from shoesearch.retrieval.rocchio import label_shown

    liked, disliked = label_shown(list(ROWS), ROWS, {"closure": "Zipper"})
    assert liked == ["zip", "both"]
    assert disliked == ["pull", "blank", "lace"]


def test_the_sharp_rule_dislikes_only_what_carries_the_old_value() -> None:
    """Narrower, and measurably worse: it marks 2.6 shoes a turn against
    3.8, and the smaller set makes a noisier centroid. Off by default."""
    from shoesearch.retrieval.rocchio import label_shown

    liked, disliked = label_shown(
        list(ROWS), ROWS, {"closure": "Zipper"}, base_row=ROWS["pull"], sharp=True
    )
    assert liked == ["zip", "both"]
    assert disliked == ["pull"]  # not "blank", not "lace"


def test_a_shoe_listing_both_values_counts_as_liked() -> None:
    """It satisfies the request. Whether it should *also* be pushed away
    from for keeping the old value is the question clean@10 asks and the
    sharp rule answers; the blunt rule deliberately does not."""
    from shoesearch.retrieval.rocchio import label_shown

    liked, _ = label_shown(["both"], ROWS, {"closure": "Zipper"})
    assert liked == ["both"]


def test_an_unparseable_request_labels_nothing_so_s3_degrades_to_s1() -> None:
    """V0's parser found no constraint at all on 60 of 240 held-out turns.
    The right floor there is S1, not an empty or arbitrary centroid."""
    from shoesearch.retrieval.rocchio import label_shown

    assert label_shown(list(ROWS), ROWS, {}) == ([], [])


def test_an_item_with_no_catalogue_row_is_skipped_not_disliked() -> None:
    """Absent ground truth is not evidence against a shoe."""
    from shoesearch.retrieval.rocchio import label_shown

    liked, disliked = label_shown(["zip", "ghost"], ROWS, {"closure": "Zipper"})
    assert liked == ["zip"]
    assert disliked == []


def test_a_bare_string_is_refused_rather_than_iterated_as_letters() -> None:
    """``satisfies(row, "gender", "Women")`` used to compare the *letters* of
    the word against the slot and quietly return False for everything. The
    MAST labeller was written against this signature and did exactly that:
    a whole run of labels read as total failure with no error anywhere. The
    shipped caller wraps correctly, so nothing in the product was affected.
    """
    from shoesearch.retrieval.rocchio import satisfies

    assert satisfies({"gender": "Women"}, "gender", ["Women"]) is True
    with pytest.raises(TypeError, match="not the string"):
        satisfies({"gender": "Women"}, "gender", "Women")
