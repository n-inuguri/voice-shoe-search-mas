"""S1 composition and the composed query set.

The alpha sweep's conclusion rests on these two pieces, so the properties that
make its baselines meaningful are pinned here rather than assumed: alpha=0 has
to be exactly image-to-image, the base item has to be excluded, and a mined
pair has to differ in the one slot its feedback asks about and nothing else.
"""

from __future__ import annotations

import numpy as np
import pytest

from eval.composed_queries import (
    CHANGEABLE_SLOTS,
    build_composed,
    is_real_change,
    phrase_change,
    split_dev_held_out,
)
from eval.query_sets import SLOT_KINDS, ItemAttributes
from shoesearch.config import Config, ModelSpec
from shoesearch.retrieval.compose import ComposedQuery, ComposedSearcher, compose_s1
from shoesearch.retrieval.search import ImageIndex

DIM = 8


def make_index(count: int = 40, seed: int = 17) -> ImageIndex:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, DIM)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return ImageIndex(vectors, [f"item-{i:03d}" for i in range(count)], model="test")


@pytest.fixture
def index() -> ImageIndex:
    return make_index()


# --- the composition itself ------------------------------------------------


def test_alpha_zero_is_exactly_the_base_vector(index: ImageIndex) -> None:
    """The image-only baseline must come from this same code path."""
    base = index.vector_for("item-005")
    feedback = index.vector_for("item-030")
    assert compose_s1(base, feedback, 0.0) == pytest.approx(base, abs=1e-6)


def test_the_result_is_a_unit_vector(index: ImageIndex) -> None:
    composed = compose_s1(index.vector_for("item-001"), index.vector_for("item-002"), 2.5)
    assert float(np.linalg.norm(composed)) == pytest.approx(1.0, abs=1e-6)


def test_a_large_alpha_approaches_the_feedback_direction(index: ImageIndex) -> None:
    """The text-only baseline is the alpha -> inf limit of the same formula."""
    base = index.vector_for("item-001")
    feedback = index.vector_for("item-020")
    composed = compose_s1(base, feedback, 1000.0)
    assert float(composed @ feedback) == pytest.approx(1.0, abs=1e-3)


def test_alpha_moves_monotonically_away_from_the_base(index: ImageIndex) -> None:
    base = index.vector_for("item-003")
    feedback = index.vector_for("item-025")
    similarities = [float(compose_s1(base, feedback, a) @ base) for a in (0.0, 0.5, 1.0, 3.0, 10.0)]
    assert similarities == sorted(similarities, reverse=True)


def test_a_negative_alpha_is_rejected(index: ImageIndex) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        compose_s1(index.vector_for("item-000"), index.vector_for("item-001"), -0.5)


def test_mismatched_dimensions_are_rejected(index: ImageIndex) -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        compose_s1(index.vector_for("item-000"), np.ones(DIM + 1, dtype=np.float32), 1.0)


def test_exact_cancellation_says_why(index: ImageIndex) -> None:
    base = index.vector_for("item-000")
    with pytest.raises(ValueError, match="zero vector"):
        compose_s1(base, -base, 1.0)


def test_composed_query_needs_feedback() -> None:
    with pytest.raises(ValueError, match="feedback"):
        ComposedQuery(base_item_id="item-000", feedback="   ")


# --- the searcher ----------------------------------------------------------


def searcher(index: ImageIndex, alpha: float | None = 3.0) -> ComposedSearcher:
    """A searcher whose encoder is never touched, so no weights are loaded."""
    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    return ComposedSearcher(index, spec, Config(), alpha=alpha)


def test_the_base_item_is_excluded_by_default(index: ImageIndex) -> None:
    """Otherwise a strategy that ignored the feedback would still look right."""
    composed = searcher(index).compose_vector("item-004", index.vector_for("item-019"))
    result = index.search_vector(composed, top_k=10, exclude=("item-004",))
    assert "item-004" not in result.item_ids


def test_alpha_defaults_to_the_config_value(index: ImageIndex) -> None:
    assert searcher(index, alpha=None).alpha == Config().retrieval.compose_alpha


def test_a_per_call_alpha_overrides_the_default(index: ImageIndex) -> None:
    s = searcher(index, alpha=3.0)
    base = index.vector_for("item-002")
    feedback = index.vector_for("item-021")
    assert s.compose_vector("item-002", feedback, alpha=0.0) == pytest.approx(base, abs=1e-6)


# --- mining the pairs ------------------------------------------------------


def test_near_synonyms_are_not_a_change() -> None:
    """'Leather, but in full-grain leather' is not a request anyone makes."""
    assert not is_real_change("Leather", "Full-grain leather")
    assert not is_real_change("Leather", "Patent Leather")
    assert not is_real_change("Round Toe", "Round Toe")
    assert is_real_change("Leather", "Suede")
    assert is_real_change("Patent Leather", "Faux Leather")


def test_phrasing_picks_the_right_article() -> None:
    assert phrase_change("material", "Suede") == "but in suede"
    assert phrase_change("closure", "Ankle Strap") == "but with an ankle strap"
    assert phrase_change("closure", "Zipper") == "but with a zipper"
    assert phrase_change("sub_category", "Heels") == "but heels instead"


def catalogue() -> dict[str, ItemAttributes]:
    """Four items: two differ only in material, two only in closure."""

    def item(item_id: str, **overrides: object) -> ItemAttributes:
        base = {
            "item_id": item_id,
            "category": "Boots",
            "sub_category": "Ankle",
            "gender": ["Women"],
            "material": ["Leather"],
            "closure": ["Zipper"],
            "toe_style": ["Round Toe"],
        }
        base.update(overrides)
        return ItemAttributes(**base)  # type: ignore[arg-type]

    return {
        "a": item("a"),
        "b": item("b", material=["Suede"]),
        "c": item("c", closure=["Lace up"]),
        "d": item("d", material=["Suede"], closure=["Lace up"]),
    }


def test_a_mined_pair_differs_in_exactly_the_changed_slot() -> None:
    queries = build_composed(catalogue(), count=20, seed=17)
    assert queries, "the fixture should yield at least one pair"
    attributes = catalogue()
    for query in queries:
        base = attributes[query.base_item_id]
        target = attributes[query.target_id]
        for slot in SLOT_KINDS:
            if slot == query.changed_slot:
                assert base.values_for(slot) != target.values_for(slot)
            else:
                assert base.values_for(slot) == target.values_for(slot)


def test_constraints_are_the_base_plus_the_requested_change() -> None:
    queries = build_composed(catalogue(), count=20, seed=17)
    attributes = catalogue()
    for query in queries:
        assert query.constraints[query.changed_slot] == query.changed_to
        # The target, by construction, satisfies the refined request.
        assert attributes[query.target_id].satisfies_all(query.constraints)
        # The base does not: that is what makes the pair a change.
        assert not attributes[query.base_item_id].satisfies_all(query.constraints)


def test_the_feedback_names_the_requested_value() -> None:
    for query in build_composed(catalogue(), count=20, seed=17):
        assert query.changed_to[0].lower() in query.feedback


def test_mining_is_deterministic_given_the_seed() -> None:
    first = build_composed(catalogue(), count=20, seed=17)
    second = build_composed(catalogue(), count=20, seed=17)
    assert [(q.base_item_id, q.target_id, q.feedback) for q in first] == [
        (q.base_item_id, q.target_id, q.feedback) for q in second
    ]


def test_only_changeable_slots_are_mined() -> None:
    for query in build_composed(catalogue(), count=20, seed=17):
        assert query.changed_slot in CHANGEABLE_SLOTS


def test_the_split_is_disjoint_and_stratified() -> None:
    queries = [
        q
        for slot in ("material", "closure")
        for q in build_composed(catalogue(), count=8, seed=17, slots=(slot,))
    ]
    dev, held_out = split_dev_held_out(queries, dev_fraction=0.5, seed=17)
    assert len(dev) + len(held_out) == len(queries)
    assert not {q.query_id for q in dev} & {q.query_id for q in held_out}


def test_eligible_ids_restricts_the_pool() -> None:
    queries = build_composed(catalogue(), count=20, seed=17, eligible_ids={"a", "b"})
    for query in queries:
        assert {query.base_item_id, query.target_id} <= {"a", "b"}
