"""The evaluation harness: targets, the scripted shopper, and the session loop.

Every comparison between V0 and V4 will be made through this code, so the
properties that make a comparison fair are pinned here: a session ends for a
stated reason, success counts at any turn rather than the last, and an empty
constraint set cannot hand a session a free win.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import numpy as np
import pytest

from eval.harness import SUCCESS_KS, run_session
from eval.query_sets import ItemAttributes
from eval.run_store import aggregate, aggregate_by_band
from eval.shopper import ScriptedShopper
from eval.targets import Target, neighbour_density, sample_targets, split_dev_held_out
from shoesearch.agents.interface import (
    Done,
    DoneReason,
    Event,
    SessionState,
    ShowResults,
    Speak,
    Utterance,
)
from shoesearch.retrieval.search import ImageIndex, SearchHit

DIM = 8


def attrs(item_id: str, **overrides: object) -> ItemAttributes:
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


CATALOGUE = {
    "target": attrs("target"),
    "match": attrs("match"),  # same attributes, different shoe
    "other": attrs("other", material=["Suede"], closure=["Lace up"]),
    "far": attrs("far", category="Sandals", sub_category="Flat", gender=["Men"]),
}

TARGET = Target(
    item_id="target",
    neighbour_density=0.9,
    band="hard",
    attributes={
        "category": ["Boots"],
        "sub_category": ["Ankle"],
        "gender": ["Women"],
        "material": ["Leather"],
        "closure": ["Zipper"],
    },
)


class ScriptedArchitecture:
    """Returns a fixed page per turn, so the loop is what is under test."""

    name = "Fake"

    def __init__(self, pages: list[list[str]]) -> None:
        self.pages = pages
        self.utterances: list[str] = []

    async def respond(self, session: SessionState, utterance: Utterance) -> AsyncIterator[Event]:
        self.utterances.append(utterance.text)
        page = self.pages[min(len(self.utterances) - 1, len(self.pages) - 1)]
        yield Speak("here you go")
        hits = [SearchHit(item_id=i, score=1.0 - n / 10, rank=n + 1) for n, i in enumerate(page)]
        yield ShowResults(hits=hits, strategy="fake")


class SilentArchitecture:
    """Shows nothing and finishes immediately."""

    name = "Silent"

    async def respond(self, session: SessionState, utterance: Utterance) -> AsyncIterator[Event]:
        yield Done(DoneReason.ERROR)


# --- the scripted shopper --------------------------------------------------


def test_the_opening_states_two_slots_not_everything() -> None:
    """Stating all five would measure single-shot retrieval, not a conversation."""
    shopper = ScriptedShopper(target=TARGET)
    opening = shopper.opening()
    assert "ankle" in opening and "women" in opening
    assert "leather" not in opening and "zipper" not in opening


def test_it_stops_when_the_target_appears() -> None:
    shopper = ScriptedShopper(target=TARGET)
    shopper.opening()
    assert shopper.react(["target", "other"], CATALOGUE) is None
    assert shopper.satisfied
    assert not shopper.gave_up


def test_it_gives_up_rather_than_repeating_itself() -> None:
    """An earlier version restated one slot and burned four turns on it."""
    shopper = ScriptedShopper(target=TARGET)
    shopper.opening()
    said = []
    for _ in range(6):
        reply = shopper.react(["far"], CATALOGUE)
        if reply is None:
            break
        said.append(reply)
    assert shopper.gave_up
    assert not shopper.satisfied
    assert len(said) == len(set(said)), f"repeated itself: {said}"


def test_it_asks_for_the_attribute_the_results_are_worst_at() -> None:
    shopper = ScriptedShopper(target=TARGET)
    shopper.opening()
    # Everything shown is suede with laces, so material and closure are both
    # missing; the shopper must name one of them, not something already met.
    reply = shopper.react(["other", "other"], CATALOGUE)
    assert reply is not None
    assert "leather" in reply or "zipper" in reply


def test_the_bare_category_is_never_said_on_its_own() -> None:
    """'shoes' carries no information and wasted a turn in the first run."""
    shopper = ScriptedShopper(target=TARGET)
    utterances = [shopper.opening()]
    while (reply := shopper.react(["far"], CATALOGUE)) is not None:
        utterances.append(reply)
    assert "boots" not in utterances, utterances


# --- the session loop ------------------------------------------------------


async def test_a_session_records_every_turn_and_stops_when_exhausted() -> None:
    architecture = ScriptedArchitecture([["far"]])
    result = await run_session(architecture, ScriptedShopper(target=TARGET), CATALOGUE, "hard")
    assert result.done_reason == str(DoneReason.ABANDONED)
    assert [t.turn for t in result.turns] == list(range(1, len(result.turns) + 1))
    assert all(t.utterance for t in result.turns)


async def test_success_counts_at_any_turn_not_only_the_last() -> None:
    """Finding the shoe then moving on is not a failure."""
    architecture = ScriptedArchitecture([["target"], ["far"], ["far"], ["far"]])
    result = await run_session(architecture, ScriptedShopper(target=TARGET), CATALOGUE, "hard")
    assert result.success_at(1)
    assert result.first_hit_turn[1] == 1


async def test_the_shopper_leaves_satisfied_when_the_target_is_shown() -> None:
    architecture = ScriptedArchitecture([["far", "target"]])
    result = await run_session(architecture, ScriptedShopper(target=TARGET), CATALOGUE, "hard")
    assert result.done_reason == str(DoneReason.SATISFIED)
    assert result.success_at(5) and not result.success_at(1)


async def test_satisfied_counts_a_different_shoe_with_the_same_attributes() -> None:
    """What a shopper accepts: leather ankle boots, not one particular SKU."""
    architecture = ScriptedArchitecture([["match"]])
    result = await run_session(architecture, ScriptedShopper(target=TARGET), CATALOGUE, "hard")
    assert result.satisfied_at(1)
    assert not result.success_at(10)  # the target itself never appeared


async def test_a_mismatch_is_not_counted_as_satisfied() -> None:
    architecture = ScriptedArchitecture([["far"]])
    result = await run_session(architecture, ScriptedShopper(target=TARGET), CATALOGUE, "hard")
    assert not any(result.satisfied_at(k) for k in SUCCESS_KS)


async def test_an_unknown_target_cannot_win_on_empty_constraints() -> None:
    """satisfies_all({}) is vacuously true, which would be a free win."""
    ghost = Target(item_id="ghost", neighbour_density=0.0, band="easy", attributes={})
    architecture = ScriptedArchitecture([["far"]])
    result = await run_session(architecture, ScriptedShopper(target=ghost), CATALOGUE, "easy")
    assert result.target_constraints == {}
    assert not any(result.satisfied_at(k) for k in SUCCESS_KS)


async def test_an_architecture_that_finishes_early_is_recorded() -> None:
    result = await run_session(SilentArchitecture(), ScriptedShopper(target=TARGET), CATALOGUE)
    assert result.done_reason == str(DoneReason.ERROR)
    assert len(result.turns) == 1


async def test_the_turn_limit_is_respected() -> None:
    architecture = ScriptedArchitecture([["far"]])

    class Chatty(ScriptedShopper):
        def react(self, shown, attributes):  # noqa: ANN001, ANN201
            return "more please"

    result = await run_session(architecture, Chatty(target=TARGET), CATALOGUE, max_turns=3)
    assert len(result.turns) == 3
    assert result.done_reason == str(DoneReason.TURN_LIMIT)


# --- targets ---------------------------------------------------------------


def make_index(count: int = 60, seed: int = 17) -> ImageIndex:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, DIM)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return ImageIndex(vectors, [f"item-{i:03d}" for i in range(count)], model="test")


def test_neighbour_density_is_higher_for_a_crowded_item() -> None:
    """A deliberate cluster must score above a lone point."""
    rng = np.random.default_rng(17)
    vectors = rng.normal(size=(40, DIM)).astype(np.float32)
    vectors[:10] = vectors[0] + rng.normal(scale=0.01, size=(10, DIM))  # a tight cluster
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index = ImageIndex(vectors, [f"item-{i:03d}" for i in range(40)], model="test")

    densities = neighbour_density(index, ["item-000", "item-039"], k=5)
    assert densities[0] > densities[1]


def test_an_item_is_not_its_own_neighbour() -> None:
    index = make_index()
    assert float(neighbour_density(index, ["item-000"], k=3)[0]) < 0.999


def test_sampling_is_banded_and_deterministic() -> None:
    index = make_index()
    catalogue = {f"item-{i:03d}": attrs(f"item-{i:03d}") for i in range(60)}
    first = sample_targets(index, catalogue, count=9, seed=17)
    second = sample_targets(index, catalogue, count=9, seed=17)
    assert [t.item_id for t in first] == [t.item_id for t in second]
    assert {t.band for t in first} == {"easy", "medium", "hard"}


def test_targets_without_enough_attributes_are_skipped() -> None:
    index = make_index()
    catalogue = {
        f"item-{i:03d}": attrs(f"item-{i:03d}", gender=[], material=[], closure=[])
        for i in range(60)
    }
    assert sample_targets(index, catalogue, count=9, seed=17, required_slots=4) == []


def test_the_dev_split_is_disjoint_and_covers_every_band() -> None:
    index = make_index()
    catalogue = {f"item-{i:03d}": attrs(f"item-{i:03d}") for i in range(60)}
    targets = sample_targets(index, catalogue, count=30, seed=17)
    dev, held_out = split_dev_held_out(targets, dev_count=9, seed=17)
    assert not {t.item_id for t in dev} & {t.item_id for t in held_out}
    assert len(dev) + len(held_out) == len(targets)
    assert {t.band for t in dev} == {t.band for t in targets}


# --- aggregation -----------------------------------------------------------


async def two_sessions() -> list:
    found = await run_session(
        ScriptedArchitecture([["target"]]), ScriptedShopper(target=TARGET), CATALOGUE, "hard"
    )
    missed = await run_session(
        ScriptedArchitecture([["far"]]), ScriptedShopper(target=TARGET), CATALOGUE, "easy"
    )
    return [found, missed]


async def test_aggregate_averages_success_over_sessions() -> None:
    rows = aggregate(await two_sessions())
    assert rows is not None
    assert rows.sessions == 2
    assert rows.success[1].mean == pytest.approx(0.5)


async def test_aggregate_by_band_reports_each_band_and_the_whole() -> None:
    """H4 is a claim about hard targets, so the bands have to be separable."""
    rows = aggregate_by_band(await two_sessions())
    assert {r.band for r in rows} == {"all", "easy", "hard"}
    hard = next(r for r in rows if r.band == "hard")
    assert hard.success[1].mean == pytest.approx(1.0)


def test_aggregate_of_nothing_is_none() -> None:
    assert aggregate([]) is None
