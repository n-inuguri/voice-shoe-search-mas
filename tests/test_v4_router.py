"""V4's classifier, and the two ways a router can quietly stop being one.

The classifier is pure and free, so it is tested directly rather than through
a session. The two integration tests that matter are the ones asserting that
the router does **not** break its branches: a turn must be recorded once, and
V0 must not go stale on the turns it did not see.
"""

from __future__ import annotations

import inspect

import pytest

from shoesearch.agents.interface import (
    Done,
    DoneReason,
    SessionState,
    ShowResults,
    Speak,
    Utterance,
)
from shoesearch.agents.v0_pipeline import Slots, Vocabulary
from shoesearch.agents.v4_router import V4Router, _BranchCost, decide

VOCABULARY = Vocabulary.from_values(
    categories=["Boots", "Shoes"],
    sub_categories=["Ankle"],
    genders=["Men", "Women"],
    materials=["Leather", "Suede"],
    closures=["Lace up", "Zipper"],
)


class Branch:
    """An architecture that records what it was asked and says so."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.seen: list[str] = []

    async def respond(self, session: SessionState, utterance: Utterance):  # noqa: ANN201
        session.record_turn(utterance)
        self.seen.append(utterance.text)
        yield Speak(f"{self.name} answered")
        yield ShowResults([])
        yield Done(DoneReason.TURN_LIMIT)


def router() -> tuple[V4Router, Branch, Branch]:
    cheap, capable = Branch("V0"), Branch("V1")
    return V4Router(cheap, capable, VOCABULARY), cheap, capable


# --- the classifier ---------------------------------------------------------


def test_a_greeting_goes_to_the_cheap_branch() -> None:
    """V0 answers it from a template. Paying a model call to say hello is the
    kind of thing a router exists to stop."""
    assert decide("hello", Slots(), VOCABULARY).branch == "V0"


def test_an_acceptance_goes_to_the_cheap_branch() -> None:
    assert decide("that's the one, perfect", Slots(), VOCABULARY).branch == "V0"


def test_a_turn_that_adds_a_constraint_goes_to_the_cheap_branch() -> None:
    decision = decide("I want leather boots", Slots(), VOCABULARY)
    assert decision.branch == "V0"
    assert set(decision.slots_added) == {"material", "category"}


def test_a_turn_with_nothing_in_the_vocabulary_goes_to_the_capable_branch() -> None:
    """"Dressier" is not a catalogue word, so V0 would parse nothing, change
    nothing and show the same ten shoes again -- its signature failure, at
    55.5% of turns (D50). This is the case the router exists for."""
    decision = decide("that one, but dressier", Slots(), VOCABULARY)
    assert decision.branch == "V1"
    assert decision.reason == "nothing in the vocabulary matched"


def test_restating_a_standing_constraint_goes_to_the_capable_branch() -> None:
    """The words parse, but they add nothing, so V0 would repeat itself just
    as surely as if they had not parsed at all."""
    standing = Slots(material="Leather", category="Boots")
    decision = decide("I want leather boots", standing, VOCABULARY)
    assert decision.branch == "V1"
    assert decision.reason == "parse restates what is already standing"


def test_changing_a_standing_constraint_goes_to_the_cheap_branch() -> None:
    decision = decide("actually suede", Slots(material="Leather"), VOCABULARY)
    assert decision.branch == "V0"
    assert decision.slots_added == ("material",)


def test_the_router_is_given_no_way_to_call_a_model() -> None:
    """Stated as a test because it is the design, not an implementation
    detail. A router that asks a model which branch to take has already paid
    the expensive branch's price before it chooses, so it could only ever be
    V1 plus overhead. Pinning the constructor stops a model being wired in
    later without someone having to delete this test and say why."""
    parameters = set(inspect.signature(V4Router.__init__).parameters)
    assert parameters == {"self", "cheap", "capable", "vocabulary", "tracer"}
    assert not any(word in parameters for word in ("router", "backend", "model", "llm"))


# --- the router ------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_turn_is_recorded_exactly_once() -> None:
    """Every architecture records the turn itself, so a router that also
    recorded would double every history it hands its own branches."""
    v4, _, _ = router()
    session = SessionState(session_id="s")
    events = [e async for e in v4.respond(session, Utterance("I want leather boots"))]
    assert len(session.turns) == 1
    assert any(isinstance(e, ShowResults) for e in events)


@pytest.mark.asyncio
async def test_each_turn_reaches_exactly_one_branch() -> None:
    v4, cheap, capable = router()
    session = SessionState(session_id="s")
    async for _ in v4.respond(session, Utterance("I want leather boots")):
        pass
    assert cheap.seen == ["I want leather boots"]
    assert capable.seen == []


@pytest.mark.asyncio
async def test_the_cheap_branch_does_not_go_stale_on_turns_it_never_saw() -> None:
    """The router parses every utterance whether or not V0 runs, because the
    parse *is* the classifier. Without that, a V0 skipped for three turns
    would answer the fourth from a picture three turns old -- and the router
    would mistake a restatement for new information."""
    v4, cheap, capable = router()
    session = SessionState(session_id="s")
    for text in ["I want leather boots", "something dressier", "I want leather boots"]:
        async for _ in v4.respond(session, Utterance(text)):
            pass
    assert cheap.seen == ["I want leather boots"]
    assert capable.seen == ["something dressier", "I want leather boots"]
    assert v4.standing_for(session).filled() == {"material": "Leather", "category": "Boots"}


@pytest.mark.asyncio
async def test_the_summary_counts_both_branches_and_the_reasons() -> None:
    v4, _, _ = router()
    session = SessionState(session_id="s")
    for text in ["hello", "I want leather boots", "something dressier"]:
        async for _ in v4.respond(session, Utterance(text)):
            pass
    summary = v4.routing_summary()
    assert summary["turns"] == 3
    assert summary["to_v0"] == 2
    assert summary["to_v1"] == 1
    assert summary["reasons"]["nothing in the vocabulary matched"] == 1


@pytest.mark.asyncio
async def test_two_sessions_do_not_share_standing_slots() -> None:
    """Carried state between targets is the bug `build_architecture` builds a
    fresh instance per session to avoid; the router keeps its own dict, so it
    has to make the same guarantee."""
    v4, _, _ = router()
    first, second = SessionState(session_id="a"), SessionState(session_id="b")
    async for _ in v4.respond(first, Utterance("I want leather boots")):
        pass
    assert v4.standing_for(second).is_empty()


class _CountingRouter:
    def __init__(self, calls: int, tokens: int) -> None:
        self.call_count = calls
        self.total_tokens = tokens


class _Branch:
    def __init__(self, router: object | None) -> None:
        if router is not None:
            self.router = router


def test_v4_reports_both_branches_model_spend() -> None:
    """V4 owns no router, so without this the run file recorded 0 calls.

    The harness fills a session's cost from ``architecture.router.call_count``.
    V4's spend lives in whichever branch the classifier picked, and a missing
    attribute read as zero, which is a number that looks measured and is not.
    """
    cost = _BranchCost(_CountingRouter(3, 100), _CountingRouter(5, 250))
    assert cost.call_count == 8
    assert cost.total_tokens == 350


def test_v4_cost_tolerates_a_branch_with_no_router() -> None:
    """V0 makes no model call and carries no router; it contributes zero."""
    cost = _BranchCost(None, _CountingRouter(5, 250))
    assert cost.call_count == 5
    assert cost.total_tokens == 250
    assert _BranchCost(None, None).call_count == 0
