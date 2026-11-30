"""The shopper probe's detector and its significance test, pinned.

This probe reported the incumbent shopper at **44.1%** off-target against its
own recorded 2.1% before anything was wrong with the model. The detector was
scoring all five describable slots, and "something with a low heel" parses as a
request for the ``Heel`` sub-category because "Heel" is a catalogue
sub-category, while heel *height* is not a describable slot and cannot be
checked against a target at all. Same family as the "Lace"/"Lace up" collision
in the failure labeller: a metric perfectly implemented and simply not about
the question.

So two things are pinned here, both of which a reader of the write-up is
entitled to assume were checked:

* the detector flags a value the target does not have and **does not** flag one
  it does, over the closure slot only, and
* :func:`fisher_exact_two_sided` agrees with `scipy.stats.fisher_exact` on the
  three tables the write-up actually quotes, since a hand-rolled exact test
  that is quietly one-sided would turn p=0.33 into p=0.16 and change what the
  probe is allowed to claim.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.shopper_candidates import (  # noqa: E402
    HEADLINE_SLOT,
    RARE_VALUE_FLOOR,
    _RecordedTarget,
    fisher_exact_two_sided,
    off_target_slots,
)

from shoesearch.agents.v0_pipeline import Vocabulary  # noqa: E402

VOCABULARY = Vocabulary.from_values(
    categories=["Shoes", "Boots"],
    sub_categories=["Heel", "Boat Shoes", "Knee High"],
    genders=["Women", "Men"],
    materials=["Leather", "Suede"],
    closures=["Zipper", "Lace up", "Pull-on", "Buckle", "Adjustable"],
    brands=["Converse", "Sole"],
)


def wants(text: str, closure: str) -> dict[str, str]:
    target = _RecordedTarget({"closure": [closure]})
    return off_target_slots(text, target, VOCABULARY, (HEADLINE_SLOT,))


def test_flags_a_closure_the_target_does_not_have() -> None:
    assert wants("I was hoping for something with a zipper", "Pull-on") == {"closure": "Zipper"}


def test_does_not_flag_the_closure_the_target_has() -> None:
    assert wants("I was hoping for something with a zipper", "Zipper") == {}


def test_ignores_a_slot_the_target_leaves_blank() -> None:
    """Unverifiable is not wrong. Counting it would measure the catalogue."""
    target = _RecordedTarget({"category": ["Shoes"]})
    assert off_target_slots("something with a zipper", target, VOCABULARY, (HEADLINE_SLOT,)) == {}


def test_scores_only_the_headline_slot() -> None:
    """The sub-category collision that produced the 44.1% must stay out.

    "a low heel" is heel height, which is not a describable slot; the detector
    saw the ``Heel`` sub-category. Scoring closure only is what makes the
    number comparable with D34's.
    """
    target = _RecordedTarget({"closure": ["Zipper"], "sub_category": ["Knee High"]})
    assert off_target_slots("something with a low heel", target, VOCABULARY, (HEADLINE_SLOT,)) == {}


@pytest.mark.parametrize(
    "table",
    [
        # The three the write-up quotes, in the order it quotes them.
        (3, 107, 1, 135),  # incumbent (common) vs llama3.1:8b
        (17, 53, 1, 90),  # mistral as shipped vs neutral example
        (7, 68, 1, 90),  # D34's constraint line vs neutral example
        # Degenerate and symmetric cases, which is where a hand-rolled exact
        # test usually goes wrong.
        (0, 10, 0, 10),
        (5, 5, 5, 5),
        (10, 0, 0, 10),
        (1, 0, 0, 1),
    ],
)
def test_fisher_matches_scipy(table: tuple[int, int, int, int]) -> None:
    a, b, c, d = table
    assert fisher_exact_two_sided(a, b, c, d) == pytest.approx(
        fisher_exact([[a, b], [c, d]])[1], rel=1e-9, abs=1e-12
    )


def test_rare_value_floor_is_below_the_common_closures() -> None:
    """A guard on the one post-hoc choice in the probe.

    The floor exists to drop ``Adjustable``, held by one item in 50,066. If it
    ever rises far enough to drop a closure a shopper could reasonably want,
    the second column stops being a correction and starts being a thumb on the
    scale.
    """
    assert RARE_VALUE_FLOOR < 70  # Snap, the least common closure that is kept
