"""The metric that exists because the other two bracket the useful range.

``satisfied@k`` saturates and ``success@k`` floors, so neither can show a
difference on this task. These tests pin the two ways a replacement could be
quietly useless: scoring an empty constraint set as a win, and averaging away
the best page a session produced.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import best_turn_precision, constraint_precision_at_k  # noqa: E402
from eval.query_sets import ItemAttributes  # noqa: E402


def item(item_id: str, **kwargs) -> ItemAttributes:  # noqa: ANN003
    base = {
        "item_id": item_id,
        "category": "Boots",
        "sub_category": "Ankle",
        "gender": ["Women"],
        "material": ["Leather"],
        "closure": ["Zipper"],
        "toe_style": ["Round Toe"],
    }
    base.update(kwargs)
    return ItemAttributes(**base)  # type: ignore[arg-type]


ATTRIBUTES = {
    "match": item("match"),
    "other": item("other", category="Shoes", material=["Suede"]),
    "half": item("half", material=["Suede"]),
}
BOOTS = {"category": ["Boots"]}


def test_precision_is_the_fraction_of_the_page_that_matches() -> None:
    assert constraint_precision_at_k(["match", "other"], BOOTS, ATTRIBUTES, 5) == 0.5


def test_a_page_where_everything_matches_scores_one() -> None:
    assert constraint_precision_at_k(["match", "half"], BOOTS, ATTRIBUTES, 5) == 1.0


def test_an_empty_constraint_set_scores_nothing_rather_than_everything() -> None:
    """``satisfies_all({})`` is vacuously true, so scoring it would hand every
    page a perfect 1.0 and quietly inflate every architecture equally -- the
    shape of bug that already cost this project a milestone's confidence."""
    assert constraint_precision_at_k(["match"], {}, ATTRIBUTES, 5) is None


def test_an_empty_page_scores_nothing_rather_than_zero() -> None:
    """A turn that showed nothing is missing data, not a failed page. Scoring
    it 0.0 would punish whichever architecture speaks without retrieving."""
    assert constraint_precision_at_k([], BOOTS, ATTRIBUTES, 5) is None


def test_only_the_top_k_count() -> None:
    page = ["other", "other", "other", "other", "other", "match"]
    assert constraint_precision_at_k(page, BOOTS, ATTRIBUTES, 5) == 0.0
    assert constraint_precision_at_k(page, BOOTS, ATTRIBUTES, 6) == 1 / 6


def test_an_unknown_item_is_skipped_not_counted_against() -> None:
    assert constraint_precision_at_k(["match", "ghost"], BOOTS, ATTRIBUTES, 5) == 1.0


def test_a_session_is_scored_on_its_best_page_not_its_average() -> None:
    """The shopper keeps the best page they were shown. A mean would let a
    strong final turn be dragged down by the weak opening every session has."""
    turns = [["other"], ["other", "match"], ["match", "half"]]
    assert best_turn_precision(turns, BOOTS, ATTRIBUTES, 5) == 1.0


def test_a_session_that_never_showed_anything_scores_nothing() -> None:
    assert best_turn_precision([[], []], BOOTS, ATTRIBUTES, 5) is None
