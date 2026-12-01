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
from eval.targets import (
    Target,
    _per_band,
    band_of,
    constraint_matches,
    neighbour_density,
    reband,
    sample_targets,
    split_dev_held_out,
)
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


def varied_catalogue(count: int = 60) -> dict[str, ItemAttributes]:
    """Items whose descriptions differ in how many shoes share them.

    Bands are quantiles of that number, so a catalogue of identical items has
    only one band and nothing about banding can be tested against it. Groups
    of 1, 3, 5, 7 ... give a real spread.
    """
    catalogue: dict[str, ItemAttributes] = {}
    group, size, made = 0, 1, 0
    while made < count:
        for _ in range(min(size, count - made)):
            catalogue[f"item-{made:03d}"] = attrs(f"item-{made:03d}", material=[f"mat-{group}"])
            made += 1
        group, size = group + 1, size + 2
    return catalogue


def test_sampling_is_banded_and_deterministic() -> None:
    index = make_index()
    catalogue = varied_catalogue()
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


# --- difficulty has to mean the same thing as the metric -------------------


def test_a_rarer_description_has_fewer_satisfying_items() -> None:
    catalogue = {
        "common-1": attrs("common-1"),
        "common-2": attrs("common-2"),
        "common-3": attrs("common-3"),
        "rare": attrs("rare", material=["Deerskin"], closure=["Elastic Gore"]),
    }
    counts = constraint_matches(catalogue, ["common-1", "rare"])
    assert counts[0] == 3, "three shoes share this description"
    assert counts[1] == 1, "only itself"


def test_a_multi_valued_slot_counts_an_overlap_not_an_equality() -> None:
    """``satisfies`` is an overlap test, so the difficulty measure must match."""
    catalogue = {
        "both": attrs("both", gender=["Men", "Women"]),
        "women": attrs("women", gender=["Women"]),
    }
    assert constraint_matches(catalogue, ["women"])[0] == 2


def test_fewer_satisfying_items_is_harder_not_easier() -> None:
    """The regression test for the banding bug found in the 2026-11-20 pilot.

    Difficulty was near-duplicate density, where *more* look-alikes is harder.
    satisfied@k asks the opposite question, so the labels came out inverted:
    V0 scored 1.000 on "hard" targets and 0.611 on "easy" ones.
    """
    labels, _, _ = band_of(np.array([5, 50, 500, 5, 50, 500]))
    by_count = dict(zip([5, 50, 500, 5, 50, 500], labels, strict=True))
    assert by_count[5] == "hard"
    assert by_count[500] == "easy"


def test_a_target_carries_both_difficulties() -> None:
    """Density stays: it is still the right difficulty for exact-item success."""
    index = make_index()
    targets = sample_targets(index, varied_catalogue(), count=9, seed=17)
    assert all(t.constraint_matches > 0 for t in targets)
    assert all(t.neighbour_density != 0.0 for t in targets)


def test_rebanding_relabels_without_redrawing() -> None:
    """Re-sampling would throw away every session already run."""
    catalogue = {f"item-{i:03d}": attrs(f"item-{i:03d}") for i in range(6)}
    catalogue["item-000"] = attrs("item-000", material=["Deerskin"])
    before = [
        Target(item_id=i, neighbour_density=0.5, band="easy", attributes={"material": ["x"]})
        for i in catalogue
    ]
    after = reband(before, catalogue)
    assert [t.item_id for t in after] == [t.item_id for t in before]
    assert {t.band for t in after} != {"easy"}


# --- the split must hand back what it was asked for ------------------------


def test_the_dev_split_keeps_the_remainder() -> None:
    """20 across three bands is 7/7/6, not 6/6/6.

    Integer division ran an 18-target dev split while the protocol, this
    function's own signature, and every document said 20.
    """
    assert _per_band(20, 3) == [7, 7, 6]
    assert sum(_per_band(20, 3)) == 20

    index = make_index()
    targets = sample_targets(index, varied_catalogue(), count=30, seed=17)
    dev, held_out = split_dev_held_out(targets, dev_count=20)
    assert len(dev) == 20
    assert len(dev) + len(held_out) == len(targets)
    assert not {t.item_id for t in dev} & {t.item_id for t in held_out}


def test_a_targets_file_written_before_rebanding_still_loads() -> None:
    assert (
        Target(item_id="x", neighbour_density=0.5, band="easy", attributes={}).constraint_matches
        == 0
    )


def test_traces_are_named_after_the_run_file_not_the_split():
    """Two arms on one split must not overwrite each other's spans.

    Keyed by split, the held-out batch destroyed five variants' traces in turn
    and the hosted arm overwrote the sixth.
    """
    from pathlib import Path

    from eval.run_harness import trace_path_for

    local = trace_path_for(Path("eval/runs/heldout-V3.json"))
    hosted = trace_path_for(Path("eval/runs/hosted-sonnet-5-5.json"))
    assert local.name == "traces-heldout-V3.jsonl"
    assert hosted.name == "traces-hosted-sonnet-5-5.jsonl"
    assert local != hosted
    assert local.parent == Path("eval/runs")


def test_the_partial_file_sits_beside_the_run_and_does_not_shadow_it():
    """A long hosted arm must leave its finished sessions on disk if it dies.

    Two rungs of the Qwen ladder died at 95/120 and 105/120 sessions on
    2026-12-01, and because the run file was one write after the last session,
    both arms were lost entire along with what they had already spent. The
    suffix keeps the partial out of the reports, which read run files by name.
    """
    from pathlib import Path

    from eval.run_harness import partial_path_for, trace_path_for

    out = Path("eval/runs/hosted-qwen3-32b.json")
    partial = partial_path_for(out)
    assert partial.name == "hosted-qwen3-32b.partial.json"
    assert partial.parent == out.parent
    assert partial != out
    assert partial != trace_path_for(out)


def test_a_session_survives_the_round_trip_through_a_run_file():
    """Resume rebuilds sessions from disk, so the trip must lose nothing.

    `first_satisfied_turn` is the trap: `satisfied_at` says only *whether* a
    k was reached, and `turns_to_satisfied` keeps the turn for k=5 alone, so a
    reconstruction from the derived keys would be quietly wrong at every other
    k and nothing downstream would complain.
    """
    from eval.harness import SessionResult, TurnRecord, session_from_dict

    original = SessionResult(
        session_id="V3-abc-17",
        architecture="V3",
        target_id="abc",
        target_band="hard",
        seed=17,
        turns=[TurnRecord(turn=1, utterance="something red", shown=["a", "b"], strategy="search")],
        done_reason="satisfied",
        first_hit_turn={1: 3, 5: 2},
        first_satisfied_turn={1: 4, 5: 2, 10: 1},
        target_constraints={"colour": ["red"]},
        model_calls=7,
        model_tokens=1234,
        shopper_calls=3,
        shopper_tokens=99,
        shopper_fallbacks=1,
        false_accept=True,
        shopper_repeats=2,
    )
    back = session_from_dict(original.as_dict())
    assert back == original
    assert back.first_satisfied_turn == {1: 4, 5: 2, 10: 1}
    assert back.as_dict() == original.as_dict()


def test_resuming_does_not_pay_for_a_session_twice():
    """The whole point: an interrupted arm re-runs only what is missing."""
    import asyncio

    from eval.harness import SessionResult
    from eval.run_harness import run_all

    carried = {
        "V3": [
            SessionResult(
                session_id=f"V3-t{i}-17", architecture="V3",
                target_id=f"t{i}", target_band="easy", seed=17,
            )
            for i in range(3)
        ]
    }
    # No targets, so nothing can run: what comes back is exactly what went in.
    out = asyncio.run(run_all(["V3"], [], None, None, None, {}, 1, done_already=carried))
    assert [s.session_id for s in out["V3"]] == ["V3-t0-17", "V3-t1-17", "V3-t2-17"]


def test_a_resumed_run_counts_the_earlier_attempts_spend_against_the_cap():
    """The ceiling is a ceiling on the arm, not on one attempt at it."""
    import pytest

    from shoesearch.llm.spend import SpendExceeded, SpendMeter

    meter = SpendMeter(2.00)
    meter.carry_in(1.50)
    assert meter.spent_usd == pytest.approx(1.50)
    # Carrying in is not a call: the per-call figures must not move.
    assert meter.calls == 0
    with pytest.raises(SpendExceeded):
        SpendMeter(1.00).carry_in(1.50)


def test_resuming_refuses_a_run_file_that_cannot_say_what_was_satisfied():
    """A silent wrong answer is worse than a loud refusal.

    Run files written before 2026-12-01 store only the derived `satisfied_at`
    flags. Reading one back with an empty `first_satisfied_turn` would score
    every carried session as never satisfied, at every k, and the aggregates
    would come out wrong and entirely plausible.
    """
    import pytest

    from eval.harness import session_from_dict

    legacy = {
        "session_id": "V3-abc-17", "architecture": "V3", "target_id": "abc",
        "target_band": "easy", "seed": 17, "satisfied_at": {"5": True},
        "turns_to_satisfied": 2, "turns": [],
    }
    with pytest.raises(ValueError, match="cannot be recovered"):
        session_from_dict(legacy)


def test_spans_are_kept_as_sessions_finish_not_only_when_a_run_survives():
    """A rung that dies should keep the calls it paid for, not just the sessions.

    The partial run file held the sessions from 2026-12-01, but the spans were
    one write at the end of the run, so every rung that failed wrote an empty
    trace and a resumed rung carried sessions with no calls behind them. The
    flush is append-only and keyed on a high-water mark, so calling it twice
    with nothing new must write nothing new.
    """
    import json
    import tempfile
    from pathlib import Path

    from eval.run_harness import flush_spans
    from shoesearch.tracing.spans import Tracer

    def traced(name: str) -> Tracer:
        tracer = Tracer()
        with tracer.span(name, kind="MODEL"):
            pass
        return tracer

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "traces-rung.jsonl"
        traces = [traced("call-a"), traced("call-b")]

        mark = flush_spans(traces, path, 0)
        assert mark == 2
        first = path.read_text().splitlines()
        assert len(first) == 2

        # Nothing finished since: the file must not grow and must not repeat.
        assert flush_spans(traces, path, mark) == 2
        assert path.read_text().splitlines() == first

        # One more session lands, as it would mid-run.
        traces.append(traced("call-c"))
        assert flush_spans(traces, path, mark) == 3
        names = [json.loads(line)["name"] for line in path.read_text().splitlines()]
        assert names == ["call-a", "call-b", "call-c"]
