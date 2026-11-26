"""The two pieces of S3 that are judgement rather than arithmetic.

``rocchio()`` itself is vector addition and the index does the rest. What can
be quietly wrong is *which shoes get called rejected* and *what counts as a
good result*, and the second of those is why the first offline run of this
probe nearly reported "the negative term does nothing".
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.alpha_sweep import score_queries  # noqa: E402
from eval.composed_queries import ComposedEvalQuery  # noqa: E402
from eval.query_sets import ItemAttributes  # noqa: E402
from eval.rocchio_probe import label  # noqa: E402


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


def clean(queries, ranked, attributes) -> list[float]:  # noqa: ANN001
    """``clean_at_10`` out of the shared scorer, which is where it lives now
    so that every strategy already on the record is reported on it."""
    return score_queries(queries, ranked, attributes, ks=[10])["clean_at_10"]


def query(**kwargs) -> ComposedEvalQuery:  # noqa: ANN003
    base = {
        "base_item_id": "base",
        "feedback": "but with a zipper",
        "target_id": "target",
        "changed_slot": "closure",
        "changed_to": ["Zipper"],
        "changed_from": ["Pull-on"],
        "constraints": {"gender": ["Women"], "closure": ["Zipper"]},
    }
    base.update(kwargs)
    return ComposedEvalQuery(**base)  # type: ignore[arg-type]


def test_rejected_means_it_still_carries_what_the_shopper_moved_away_from() -> None:
    attributes = {
        "still_pull_on": item("still_pull_on", closure=["Pull-on"]),
        "has_zip": item("has_zip", closure=["Zipper"]),
        "neither": item("neither", closure=["Lace up"]),
    }
    disliked, liked = label(query(), list(attributes), attributes)
    assert disliked == ["still_pull_on"]
    assert liked == ["has_zip"]


def test_a_shoe_with_no_value_in_that_slot_joins_neither_centroid() -> None:
    """Zappos leaves slots blank. Guessing which way a blank goes would put
    shoes into a centroid on no evidence, and the centroid is the whole
    mechanism."""
    attributes = {"blank": item("blank", closure=[])}
    disliked, liked = label(query(), ["blank"], attributes)
    assert disliked == []
    assert liked == []


def test_a_shoe_listing_both_values_is_rejected_rather_than_kept() -> None:
    """"Pull-on;Zip" satisfies the request *and* keeps what was rejected.
    cons@10 counts it as a success, which is exactly the blindness
    ``clean_at_10`` exists to remove, so ``label`` must not call it liked."""
    attributes = {"both": item("both", closure=["Pull-on", "Zipper"])}
    disliked, liked = label(query(), ["both"], attributes)
    assert disliked == ["both"]
    assert liked == []


def test_clean_at_10_refuses_a_shoe_that_still_has_the_old_value() -> None:
    """The point of the metric. ``satisfies_all`` is true for this shoe --
    it is a women's shoe with a zip -- so cons@10 scores it 1.0 while the
    shopper is looking at the pull-on they asked to be rid of."""
    attributes = {"both": item("both", closure=["Pull-on", "Zipper"])}
    assert clean([query()], [["both"]], attributes) == [0.0]


def test_clean_at_10_accepts_a_shoe_that_satisfies_and_has_dropped_the_old() -> None:
    attributes = {"clean": item("clean", closure=["Zipper"])}
    assert clean([query()], [["clean"]], attributes) == [1.0]


def test_clean_at_10_is_a_fraction_of_the_ten_shown() -> None:
    attributes = {
        "clean": item("clean", closure=["Zipper"]),
        "both": item("both", closure=["Pull-on", "Zipper"]),
        "wrong": item("wrong", gender=["Men"], closure=["Zipper"]),
        "deep": item("deep", closure=["Zipper"]),
    }
    # Only the first ten count, so "deep" at rank 11 must not be scored.
    ranked = ["clean", "both", "wrong"] + ["clean"] * 7 + ["deep"]
    assert clean([query()], [ranked], attributes) == [8 / 10]


def test_an_unknown_item_id_is_skipped_rather_than_scored_as_a_failure() -> None:
    """A result the attribute store has never heard of is missing ground
    truth, not a bad shoe; counting it as a miss would punish whichever
    strategy reaches furthest into the catalogue."""
    attributes = {"clean": item("clean", closure=["Zipper"])}
    assert clean([query()], [["clean", "ghost"]], attributes) == [1.0]
