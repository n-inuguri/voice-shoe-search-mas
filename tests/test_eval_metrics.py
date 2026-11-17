"""Metrics and query-set construction.

The M1 verdict rests on these, so they are tested rather than trusted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.metrics import (
    bootstrap_ci,
    hit_at_k,
    precision_at_k,
    rank_of,
    reciprocal_rank,
    summarise,
)
from eval.query_sets import ConstraintIndex, ItemAttributes, load_handwritten, render

RANKED = ["a", "b", "c", "d", "e"]


def test_hit_at_k_respects_the_cutoff() -> None:
    assert hit_at_k(RANKED, "a", 1)
    assert not hit_at_k(RANKED, "c", 2)
    assert hit_at_k(RANKED, "c", 3)


def test_rank_is_one_based_and_missing_is_none() -> None:
    assert rank_of(RANKED, "a") == 1
    assert rank_of(RANKED, "e") == 5
    assert rank_of(RANKED, "z") is None


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(RANKED, "a") == 1.0
    assert reciprocal_rank(RANKED, "b") == 0.5
    assert reciprocal_rank(RANKED, "z") == 0.0


def test_precision_at_k_counts_only_the_top_k() -> None:
    relevant = {"a", "c", "e"}
    assert precision_at_k(RANKED, 4, lambda i: i in relevant) == 0.5
    assert precision_at_k(RANKED, 2, lambda i: i in relevant) == 0.5
    assert precision_at_k([], 5, lambda i: True) == 0.0


def test_precision_at_k_shorter_than_k_divides_by_what_was_returned() -> None:
    assert precision_at_k(["a", "b"], 10, lambda i: i == "a") == 0.5


def test_bootstrap_brackets_the_mean() -> None:
    interval = bootstrap_ci([0.0, 1.0] * 50, seed=17)
    assert interval.mean == pytest.approx(0.5)
    assert interval.low < interval.mean < interval.high


def test_bootstrap_is_deterministic_given_the_seed() -> None:
    values = [0.0, 1.0, 1.0, 0.0, 1.0]
    assert bootstrap_ci(values, seed=17) == bootstrap_ci(values, seed=17)


def test_bootstrap_handles_degenerate_inputs() -> None:
    assert bootstrap_ci([]).mean != bootstrap_ci([]).mean  # nan
    single = bootstrap_ci([0.7])
    assert (single.mean, single.low, single.high) == (0.7, 0.7, 0.7)


def test_bootstrap_on_a_constant_sample_has_zero_width() -> None:
    interval = bootstrap_ci([1.0] * 20)
    assert interval.low == interval.high == 1.0


# --- attribute matching ---------------------------------------------------


def item(**kwargs: object) -> ItemAttributes:
    base = {
        "item_id": "i1",
        "category": "Boots",
        "sub_category": "Ankle",
        "gender": ["Women"],
        "material": ["Leather"],
        "closure": ["Zipper"],
        "toe_style": ["Round Toe"],
    }
    base.update(kwargs)
    return ItemAttributes(**base)  # type: ignore[arg-type]


def test_satisfies_all_requires_every_stated_slot() -> None:
    assert item().satisfies_all({"sub_category": ["Ankle"], "gender": ["Women"]})
    assert not item().satisfies_all({"sub_category": ["Ankle"], "gender": ["Men"]})


def test_a_multi_valued_slot_matches_on_overlap() -> None:
    """'Men;Women' is two audiences; a query for either should match."""
    assert item(gender=["Men", "Women"]).satisfies("gender", ["Men"])
    assert item(material=["Leather", "Suede"]).satisfies("material", ["Suede"])


def test_matching_is_case_insensitive() -> None:
    assert item().satisfies("material", ["leather"])


def test_an_unstated_slot_is_vacuously_satisfied() -> None:
    assert item().satisfies("material", [])
    assert item().satisfies_all({})


def test_a_missing_attribute_fails_a_stated_slot() -> None:
    assert not item(material=[]).satisfies("material", ["Leather"])


# --- templated rendering --------------------------------------------------


def test_render_produces_text_and_matching_constraints() -> None:
    text, constraints = render(item())
    assert "leather" in text
    assert "ankle boots" in text
    assert "zipper" in text
    assert "for women" in text
    assert constraints["sub_category"] == ["Ankle"]
    assert constraints["gender"] == ["Women"]


def test_a_rendered_query_is_satisfied_by_its_own_target() -> None:
    """If an item fails its own query, the metric is measuring the renderer."""
    target = item()
    _, constraints = render(target)
    assert target.satisfies_all(constraints)


def test_render_skips_attributes_the_item_does_not_have() -> None:
    text, constraints = render(item(material=[], closure=[], gender=[]))
    assert "material" not in constraints
    assert "closure" not in constraints
    assert "gender" not in constraints
    assert text == "ankle boots"


def test_render_picks_the_right_article() -> None:
    text, _ = render(item(closure=["Ankle Strap"]))
    assert "with an ankle strap" in text
    text, _ = render(item(closure=["Zipper"]))
    assert "with a zipper" in text


# --- hand-written set -----------------------------------------------------


def test_handwritten_queries_load() -> None:
    path = Path(__file__).resolve().parents[1] / "eval" / "handwritten_queries.json"
    queries = load_handwritten(path)
    assert len(queries) == 30
    assert all(q.target_id is None for q in queries)
    assert all(q.text and q.constraints for q in queries)
    assert len({q.query_id for q in queries}) == 30


def test_handwritten_constraints_use_known_slots() -> None:
    from eval.query_sets import SLOT_KINDS

    path = Path(__file__).resolve().parents[1] / "eval" / "handwritten_queries.json"
    for query in load_handwritten(path):
        for slot in query.constraints:
            assert slot in SLOT_KINDS, f"{query.query_id} uses unknown slot {slot!r}"


def test_handwritten_file_is_valid_json_list() -> None:
    path = Path(__file__).resolve().parents[1] / "eval" / "handwritten_queries.json"
    assert isinstance(json.loads(path.read_text()), list)


# --- summarising ----------------------------------------------------------


def test_summarise_builds_a_reportable_dict() -> None:
    report = summarise(
        model="m",
        query_set="templated",
        hits={1: [1.0, 0.0], 10: [1.0, 1.0]},
        precisions={10: [0.8, 0.6]},
        reciprocal_ranks=[1.0, 0.25],
        ranks=[1, 4],
    )
    payload = report.as_dict()
    assert payload["recall_at"]["10"]["mean"] == pytest.approx(1.0)
    assert payload["attribute_precision_at"]["10"]["mean"] == pytest.approx(0.7)
    assert payload["median_rank_of_target_when_found"] == 2.5


def test_summarise_without_targets_reports_no_recall() -> None:
    report = summarise(model="m", query_set="handwritten", hits={}, precisions={10: [0.9]})
    assert report.recall == {}
    assert report.mrr is None
    assert report.as_dict()["median_rank_of_target_when_found"] is None


# --- baselines the headline numbers are read against ----------------------


def constraint_index() -> ConstraintIndex:
    catalogue = {
        "a": item(item_id="a"),
        "b": item(item_id="b", material=["Suede"]),
        "c": item(item_id="c", sub_category="Heels", gender=["Women"]),
        "d": item(item_id="d", gender=["Men"], sub_category="Oxfords"),
    }
    return ConstraintIndex(catalogue)


def test_constraint_index_counts_matching_items() -> None:
    index = constraint_index()
    assert index.matching_size({"gender": ["Women"]}) == 3
    assert index.matching_size({"sub_category": ["Ankle"]}) == 2
    assert index.matching_size({"sub_category": ["Ankle"], "material": ["Suede"]}) == 1


def test_constraint_index_intersects_across_slots_and_unions_within() -> None:
    index = constraint_index()
    # a, c and d default to Leather and b is Suede, so the union is all four.
    assert index.matching_size({"material": ["Leather", "Suede"]}) == 4
    assert index.matching_size({"material": ["Leather"], "gender": ["Men"]}) == 1


def test_constraint_index_handles_an_impossible_query() -> None:
    index = constraint_index()
    assert index.matching_size({"material": ["Unobtainium"]}) == 0
    assert index.oracle_recall_at({"material": ["Unobtainium"]}, 10) == 0.0


def test_chance_precision_is_the_matching_share() -> None:
    index = constraint_index()
    assert index.chance_precision({"gender": ["Women"]}) == pytest.approx(3 / 4)


def test_oracle_recall_caps_at_one() -> None:
    """A perfect matcher cannot order within the set it matched."""
    index = constraint_index()
    # 3 items match, so the target is 1-in-3 at k=1 and certain by k=3.
    assert index.oracle_recall_at({"gender": ["Women"]}, 1) == pytest.approx(1 / 3)
    assert index.oracle_recall_at({"gender": ["Women"]}, 3) == 1.0
    assert index.oracle_recall_at({"gender": ["Women"]}, 50) == 1.0
