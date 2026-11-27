"""The caption scorer must credit a correct caption and still catch a wrong one.

The first version of this scorer compared raw substrings. The catalogue writes
``Boots``, ``Knee High`` and ``Pull-on``; a caption writes "boot", "knee-high"
and "pull tab". So a caption naming every attribute correctly scored **25%**,
both candidate models scored within one point of each other, and the gate
reported that neither described the shoes. That verdict was the scorer's, not
the models'.

It is the same fault as the contraction bug in the STT spike, where "I'm"
against "I am" turned a flawless transcript into two word errors, and it has
the same tell: when every model fails identically, suspect the instrument.

These tests pin both directions. A caption that states the attributes must
score them, whatever its surface form, and a caption that states the *wrong*
value must not be credited, because a scorer that cannot fail is not a scorer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.vlm_caption_choice import _states, _tokens, score_caption

VOCABULARY = {
    "category": {"boots", "sandals", "shoes", "slippers"},
    "sub_category": {"ankle", "knee high", "mid-calf", "flat", "heel", "boat shoes"},
    "material": {"leather", "suede", "patent leather", "rubber", "synthetic", "mesh"},
    "closure": {"buckle", "lace up", "pull-on", "zipper", "elastic gore", "hook and loop"},
}

KNEE_HIGH_BOOT = {
    "category": "Boots",
    "sub_category": "Knee High",
    "material": "Leather",
    "closure": "Pull-on",
}


def test_a_fully_correct_caption_scores_one() -> None:
    """The caption the old scorer gave 25%."""
    grounded, invented = score_caption(
        "A beige knee-high leather boot with a pull tab on the side for closure",
        KNEE_HIGH_BOOT,
        VOCABULARY,
    )
    assert grounded == pytest.approx(1.0)
    assert invented is False


@pytest.mark.parametrize(
    "caption",
    [
        "a knee high leather boot that you pull on",
        "A Knee-High Leather Boot, Pull-On",
        "leather knee-high boots with a pull loop",
    ],
)
def test_surface_form_does_not_change_the_score(caption: str) -> None:
    """Plural, hyphen, case and spacing are not evidence about the model."""
    grounded, _ = score_caption(caption, KNEE_HIGH_BOOT, VOCABULARY)
    assert grounded == pytest.approx(1.0)


def test_a_wrong_material_is_not_credited() -> None:
    """The scorer must still be able to fail, or it measures nothing."""
    grounded, _ = score_caption(
        "A tan suede knee-high boot that you pull on", KNEE_HIGH_BOOT, VOCABULARY
    )
    assert grounded == pytest.approx(0.75)


def test_an_unstated_attribute_is_not_credited() -> None:
    """Saying nothing about height is a miss, not a pass."""
    grounded, _ = score_caption(
        "A leather boot with a pull tab", KNEE_HIGH_BOOT, VOCABULARY
    )
    assert grounded == pytest.approx(0.75)


#: Values ever recorded together on one item, so not contradictions. Mirrors
#: what `build_compatibility` reads off the catalogue: `closure` is
#: multi-valued on 140 of 158 distinct strings, and "Ankle Strap" sits beside
#: "Buckle" on 1,106 items.
COMPATIBLE = {
    "closure": {"ankle strap": {"buckle"}, "buckle": {"ankle strap"}},
    "material": {"patent leather": {"leather"}, "leather": {"patent leather"}},
    "sub_category": {},
    "category": {},
}


def test_invention_is_reported_for_an_exclusive_value() -> None:
    """"Knee High" and "Ankle" never co-occur, so claiming both is a contradiction."""
    ankle_boot = dict(KNEE_HIGH_BOOT, sub_category="Ankle")
    _, invented = score_caption(
        "A knee-high leather boot you pull on", ankle_boot, VOCABULARY, COMPATIBLE
    )
    assert invented is True


def test_a_compatible_extra_feature_is_not_invention() -> None:
    """The catalogue lists features, not alternatives, and its list is partial.

    A buckled sandal really can have an ankle strap: the two are recorded
    together on 1,106 items. Counting the caption's extra true feature as
    invention scores the catalogue's gaps as the model's errors, and that was
    17 of the 30 events that failed the gate.
    """
    sandal = {
        "category": "Sandals",
        "sub_category": "Flat",
        "material": "Leather",
        "closure": "Buckle",
    }
    _, invented = score_caption(
        "A tan ankle strap sandal with a gold buckle closure",
        sandal,
        VOCABULARY | {"closure": VOCABULARY["closure"] | {"ankle strap"}},
        COMPATIBLE,
    )
    assert invented is False


def test_without_a_compatibility_map_everything_unlisted_is_invention() -> None:
    """The old behaviour, kept explicit so the change is visible in the tests."""
    sandal = {
        "category": "Sandals",
        "sub_category": "Flat",
        "material": "Leather",
        "closure": "Buckle",
    }
    _, invented = score_caption(
        "A tan ankle strap sandal with a gold buckle closure",
        sandal,
        VOCABULARY | {"closure": VOCABULARY["closure"] | {"ankle strap"}},
    )
    assert invented is True


def test_token_matching_does_not_match_inside_a_longer_word() -> None:
    """Substring matching would credit 'zip' for 'zipper' and 'flat' for 'flatten'."""
    assert _states(_tokens("the leather flattens over time"), "flat") is False
    assert _states(_tokens("a side zip boot"), "zip") is True


def test_the_prompt_asks_for_exactly_what_is_scored() -> None:
    """The original prompt asked for colour and heel and never for leg height.

    `sub_category` is a quarter of the score, so a model was penalised for
    omitting a fact the prompt told it not to bother with.
    """
    from experiments.vlm_caption_choice import CHECKED, PROMPT

    assert CHECKED == ("category", "sub_category", "material", "closure")
    lowered = PROMPT.casefold()
    assert "type of shoe" in lowered
    assert "how high" in lowered
    assert "material" in lowered
    assert "fastens" in lowered
    assert "colour" not in lowered
