"""The LLM shopper (D8), exercised against a fake backend.

No Ollama here on purpose. What is pinned is the behaviour that makes a run
trustworthy: the shopper's own model spend stays separate from the
architecture's, an unusable generation costs a turn rather than the session,
and a premature "that's the one" is recorded as a false accept rather than
scored as a win.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest

from eval.harness import run_session
from eval.query_sets import ItemAttributes
from eval.shopper import (
    LLMShopper,
    Shopper,
    _said_before,
    describe_shown,
    describe_target,
    parse_reaction,
)
from eval.targets import Target
from shoesearch.agents.interface import Event, SessionState, ShowResults, Speak, Utterance
from shoesearch.llm.router import ModelRouter
from shoesearch.retrieval.search import SearchHit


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
    "other": attrs("other", material=["Suede"], closure=["Lace up"]),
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


def shopper_with(*replies: str, target: Target = TARGET) -> LLMShopper:
    """An LLM shopper whose backend replays `replies` in order."""
    router = ModelRouter.with_fake(responses=list(replies))
    return LLMShopper(target=target, router=router)


def reaction(done: str, say: str = "") -> str:
    return json.dumps({"done": done, "say": say})


class PageArchitecture:
    """Shows a fixed page per turn, so the shopper is what is under test."""

    name = "Fake"

    def __init__(self, pages: list[list[str]]) -> None:
        self.pages = pages
        self.utterances: list[str] = []

    async def respond(self, session: SessionState, utterance: Utterance) -> AsyncIterator[Event]:
        self.utterances.append(utterance.text)
        page = self.pages[min(len(self.utterances) - 1, len(self.pages) - 1)]
        yield Speak("here you go")
        yield ShowResults(
            hits=[SearchHit(item_id=i, score=1.0, rank=n + 1) for n, i in enumerate(page)],
            strategy="fake",
        )


# --- the prompt's view of the world ----------------------------------------


def test_the_target_is_described_without_leaking_its_id() -> None:
    """The shopper knows what it wants, never which row answers it."""
    described = describe_target(TARGET.attributes)
    assert "leather" in described
    assert "zipper" in described
    assert "target" not in described


def test_only_the_top_of_the_page_is_shown() -> None:
    """A shopper glances at the first few, and a long prompt is a slow turn."""
    shown = describe_shown(["target"] * 9, CATALOGUE, limit=5)
    assert len(shown.splitlines()) == 5


def test_an_unknown_item_is_skipped_rather_than_crashing() -> None:
    assert describe_shown(["ghost"], CATALOGUE) == "- nothing yet"


# --- parsing whatever the model produced -----------------------------------


@pytest.mark.parametrize(
    "text",
    [
        '{"done": "no", "say": "in suede"}',
        'Sure! ```json\n{"done": "no", "say": "in suede"}\n```',
        'Here you go: {"done":"no","say":"in suede"} -- hope that helps',
    ],
)
def test_a_reaction_survives_fences_and_commentary(text: str) -> None:
    """Small local models wrap JSON in prose; a strict parser measures itself."""
    assert parse_reaction(text) == ("no", "in suede")


def test_an_unparseable_reaction_is_reported_rather_than_guessed() -> None:
    assert parse_reaction("I think maybe the brown ones?") is None


def test_a_continuing_reaction_must_actually_say_something() -> None:
    """``done: no`` with nothing to say would leave the query unchanged."""
    assert parse_reaction('{"done": "no", "say": ""}') is None


# --- the shopper -----------------------------------------------------------


def test_it_is_a_shopper() -> None:
    assert isinstance(shopper_with("boots please"), Shopper)


def test_the_opening_is_one_spoken_sentence() -> None:
    shopper = shopper_with("I'm after some ankle boots for women. They should be leather.")
    assert shopper.opening() == "I'm after some ankle boots for women."


def test_an_empty_opening_falls_back_to_the_script() -> None:
    shopper = shopper_with("   ")
    assert shopper.opening().startswith("I'm looking for")
    assert shopper.fallbacks == 1


def test_an_unparseable_reaction_falls_back_without_losing_the_turn() -> None:
    shopper = shopper_with("boots please", "no idea really")
    shopper.opening()
    reply = shopper.react(["other"], CATALOGUE)
    assert reply
    assert shopper.fallbacks == 1


def test_the_fallback_does_not_repeat_what_the_model_already_said() -> None:
    """The understudy's bookkeeping advances even when the model answered."""
    shopper = shopper_with(
        "I'd like ankle boots for women.",
        reaction("no", "in leather"),
        "mumble",
    )
    shopper.opening()
    shopper.react(["other"], CATALOGUE)
    fallback = shopper.react(["other"], CATALOGUE)
    assert fallback not in {"ankle", "for women"}


def test_finding_the_shoe_ends_the_session() -> None:
    shopper = shopper_with("boots please", reaction("found", "that's the one"))
    shopper.opening()
    assert shopper.react(["target"], CATALOGUE) is None
    assert shopper.satisfied
    assert shopper.false_accepts == 0


def test_accepting_the_wrong_shoe_is_recorded_not_scored_as_a_win() -> None:
    """A shopper who settles is a real outcome; it must not read as success."""
    shopper = shopper_with("boots please", reaction("found", "close enough"))
    shopper.opening()
    assert shopper.react(["other"], CATALOGUE) is None
    assert shopper.satisfied
    assert shopper.false_accepts == 1


def test_repeating_itself_ends_the_session_rather_than_burning_turns() -> None:
    """An unchanged query buys nothing; the scripted shopper gives up for this."""
    shopper = shopper_with(
        "I'd like ankle boots.",
        reaction("no", "something with a buckle"),
        reaction("no", "can you show me something with a buckle, please?"),
    )
    shopper.opening()
    assert shopper.react(["other"], CATALOGUE) == "something with a buckle"
    assert shopper.react(["other"], CATALOGUE) is None
    assert shopper.repeats == 1
    assert shopper.gave_up


def test_filler_alone_does_not_make_a_new_request() -> None:
    assert _said_before("show me some options", ["options"])
    assert not _said_before("in suede", ["in leather"])


def test_giving_up_is_distinct_from_being_satisfied() -> None:
    shopper = shopper_with("boots please", reaction("give_up", "never mind"))
    shopper.opening()
    assert shopper.react(["other"], CATALOGUE) is None
    assert shopper.gave_up
    assert not shopper.satisfied


# --- what the harness records ----------------------------------------------


@pytest.mark.asyncio
async def test_the_shoppers_spend_is_kept_out_of_the_architectures() -> None:
    """V0 makes no model call; being evaluated must not make it look like it does."""
    shopper = shopper_with("boots please", reaction("found", "that's it"))
    architecture = PageArchitecture([["target"]])

    result = await run_session(architecture, shopper, CATALOGUE, "hard")

    assert result.model_calls == 0
    assert result.model_tokens == 0
    assert result.shopper_calls == 2
    assert result.shopper_tokens > 0


@pytest.mark.asyncio
async def test_a_false_accept_reaches_the_run_file() -> None:
    shopper = shopper_with("boots please", reaction("found", "close enough"))
    architecture = PageArchitecture([["other"]])

    result = await run_session(architecture, shopper, CATALOGUE, "hard")

    assert result.false_accept
    assert result.as_dict()["false_accept"]
    # The catalogue, not the shopper, decides whether this was a success.
    assert not result.success_at(5)


@pytest.mark.asyncio
async def test_a_scripted_shopper_records_no_shopper_spend() -> None:
    from eval.shopper import ScriptedShopper

    result = await run_session(
        PageArchitecture([["target"]]), ScriptedShopper(target=TARGET), CATALOGUE, "hard"
    )
    assert result.shopper_calls == 0
    assert not result.false_accept


# --- the shopper must vary between runs ------------------------------------


def test_the_shopper_samples_so_repeats_of_a_target_differ() -> None:
    """D8 asks for 3 runs per target; greedy decoding makes them identical.

    The system under test stays at temperature 0 (D26) -- a variant answering
    differently each run cannot be compared. The *shopper* is the opposite
    case: it is the input, and zero spread across seeds would collapse every
    confidence interval to a point and report false precision.
    """
    from eval.run_harness import build_shopper
    from shoesearch.config import Config

    config = Config()
    first = build_shopper("llm", TARGET, 17, config, config.llm.shopper_model)
    second = build_shopper("llm", TARGET, 18, config, config.llm.shopper_model)

    options = [s.router.backend().options for s in (first, second)]
    assert options[0]["temperature"] > 0.0, "greedy would make the repeats identical"
    assert options[0]["seed"] != options[1]["seed"], "the seed must reach the model"


def test_the_scripted_shopper_stays_free_of_a_router() -> None:
    """It must keep running in CI, with no Ollama and no model call."""
    from eval.run_harness import build_shopper
    from shoesearch.config import Config

    shopper = build_shopper("scripted", TARGET, 17, Config(), "unused")
    assert getattr(shopper, "router", None) is None
