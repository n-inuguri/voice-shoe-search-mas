"""V2 talker-reasoner: the first variant that fans out.

What is pinned here is the premise rather than the plumbing. V2 only earns its
second model if it speaks before it has searched, if the talker cannot invent
results it has not seen, and if a failure in either half leaves the other half
working. The token accounting has to survive the fan-out too: a branch that
counted only its own calls would make a multi-agent variant look cheaper than
it is, which is the comparison this project exists to make.
"""

from __future__ import annotations

import pytest

from shoesearch.agents.interface import SessionState, ShowResults, Speak, Utterance
from shoesearch.agents.v2_talker_reasoner import TALKER_PROMPT, V2TalkerReasoner
from shoesearch.llm.router import FakeLLM, ModelRouter
from shoesearch.retrieval.search import SearchHit, SearchResult
from shoesearch.tracing import SpanKind, Tracer


class FakeTools:
    """A deterministic page of hits, recording what it was asked."""

    def __init__(self, count: int = 3) -> None:
        self.count = count
        self.text_queries: list[str] = []
        self.similar_to: list[str] = []
        self.composed: list[tuple[str, str]] = []
        self.rewritten: list[tuple[str, str]] = []

    def _page(self) -> SearchResult:
        return SearchResult(
            hits=[
                SearchHit(item_id=f"item-{n}", score=1.0 - n / 10, rank=n + 1)
                for n in range(self.count)
            ],
            model="fake",
            strategy="fake",
        )

    def search_text(self, query: str, top_k: int = 10, exclude=()) -> SearchResult:  # noqa: ANN001
        self.text_queries.append(query)
        return self._page()

    def search_similar(self, item_id: str, top_k: int = 10) -> SearchResult:
        self.similar_to.append(item_id)
        return self._page()

    def search_composed(self, item_id: str, feedback: str, top_k: int = 10, exclude=()) -> SearchResult:  # noqa: ANN001, E501
        self.composed.append((item_id, feedback))
        return self._page()

    def search_rewritten(self, item_id: str, feedback: str, top_k: int = 10, exclude=()) -> SearchResult:  # noqa: ANN001, E501
        self.rewritten.append((item_id, feedback))
        return self._page()

    def get_item_details(self, item_ids: list[str]) -> dict:
        return {i: {"brand": "Fake", "material": "Leather"} for i in item_ids}


def build(
    talker: str = "Let me look for leather boots for you.",
    reasoner: str = '{"tool": "search_text", "query": "leather boots"}',
    tracer: Tracer | None = None,
) -> tuple[V2TalkerReasoner, FakeTools, ModelRouter]:
    tools = FakeTools()
    router = ModelRouter(
        {
            "talker": FakeLLM(responses=[talker], name="fake-talker"),
            "reasoner": FakeLLM(responses=[reasoner], name="fake-reasoner"),
        },
        default="reasoner",
        tracer=tracer,
    )
    return V2TalkerReasoner(tools, router, top_k=10), tools, router


async def collect(agent: V2TalkerReasoner, text: str, session: SessionState | None = None) -> list:
    session = session or SessionState(session_id="t")
    return [event async for event in agent.respond(session, Utterance(text=text))]


# --- the premise -----------------------------------------------------------


@pytest.mark.asyncio
async def test_it_speaks_before_it_shows() -> None:
    """The entire reason V2 exists. V1 emits both together at the end."""
    agent, _, _ = build()
    events = await collect(agent, "leather boots")

    assert isinstance(events[0], Speak), "the shopper must hear something first"
    assert any(isinstance(e, ShowResults) for e in events)
    spoke_at = next(n for n, e in enumerate(events) if isinstance(e, Speak))
    showed_at = next(n for n, e in enumerate(events) if isinstance(e, ShowResults))
    assert spoke_at < showed_at


@pytest.mark.asyncio
async def test_the_talker_is_never_shown_the_results() -> None:
    """It speaks before the search returns, so describing them is invention.

    "False attribute claims" is a metric this project reports, and V1 already
    produced one when its reply prompt was handed raw item ids. The talker's
    prompt must not leave room for the same mistake.
    """
    agent, _, router = build()
    await collect(agent, "leather boots")

    talker_prompts = [p for p in router.backend("talker").prompts]
    assert len(talker_prompts) == 1
    prompt = talker_prompts[0]
    assert "item-0" not in prompt, "the talker was handed a result"
    assert "do not mention any shoe" in prompt.lower()


def test_the_talker_prompt_says_it_has_no_results() -> None:
    rendered = TALKER_PROMPT.format(utterance="boots", history="")
    assert "not seen any shoes yet" in rendered.lower()


def test_the_talker_prompt_does_not_ask_for_a_restatement() -> None:
    """It used to, directly beneath its own "one sentence" rule.

    `qwen3:1.7b` obeyed both: "I'm looking for leather heels for women. You
    asked for leather heels for women." -- every reply, twice over. Small
    models take a contradictory instruction literally rather than resolving
    it, so the contradiction is the defect, not the model. Removing the line
    took it to 0 of 6 replies over one sentence (D33).
    """
    rendered = TALKER_PROMPT.format(utterance="boots", history="").lower()
    assert "repeat back" not in rendered
    assert "say it once" in rendered


# --- independence of the two halves -----------------------------------------


@pytest.mark.asyncio
async def test_a_silent_talker_does_not_cost_the_turn_its_results() -> None:
    agent, tools, _ = build(talker="   ")
    events = await collect(agent, "leather boots")

    assert any(isinstance(e, ShowResults) for e in events)
    assert isinstance(events[0], Speak), "a fallback line, but still a line"
    assert agent.fallbacks == 1


@pytest.mark.asyncio
async def test_an_unparseable_reasoner_still_searches() -> None:
    agent, tools, _ = build(reasoner="I think maybe boots?")
    events = await collect(agent, "leather boots")

    assert tools.text_queries == ["leather boots"], "fell back to the raw utterance"
    assert any(isinstance(e, ShowResults) for e in events)
    assert agent.fallbacks == 1


@pytest.mark.asyncio
async def test_a_hallucinated_item_id_is_a_tool_error_not_a_crash() -> None:
    agent, tools, _ = build(reasoner='{"tool": "search_similar"}')
    events = await collect(agent, "something like that")

    # No item has been shown yet, so search_similar cannot run.
    assert any(isinstance(e, ShowResults) for e in events)
    assert agent.fallbacks == 1


# --- accounting and tracing across the fan-out -------------------------------


@pytest.mark.asyncio
async def test_both_branches_count_against_the_same_turn() -> None:
    """A branch counting only its own calls would understate a fan-out."""
    agent, _, router = build()
    await collect(agent, "leather boots")

    assert router.call_count == 2, "one talker call, one reasoner call"
    assert router.total_tokens > 0


@pytest.mark.asyncio
async def test_every_branch_span_is_parented_to_the_turn() -> None:
    """D20: without per-branch views this is where the tree goes wrong."""
    tracer = Tracer()
    agent, _, _ = build(tracer=tracer)

    with tracer.span("turn", SpanKind.TURN) as turn:
        await collect(agent, "leather boots")

    model_spans = [s for s in tracer.spans if s.kind is SpanKind.MODEL]
    assert len(model_spans) == 2
    assert all(s.parent_id == turn.span_id for s in model_spans), "2 of 2, not 1 of 2"
    assert all(s.trace_id == tracer.trace_id for s in model_spans)


@pytest.mark.asyncio
async def test_the_two_halves_use_different_models() -> None:
    """Otherwise V2 is V1 with extra steps and no latency to gain."""
    agent, _, router = build()
    await collect(agent, "leather boots")

    purposes = {c.purpose: c.model for c in router.calls}
    assert purposes["v2_talk"] == "fake-talker"
    assert purposes["v2_tool_choice"] == "fake-reasoner"


# --- the shared interface ----------------------------------------------------


@pytest.mark.asyncio
async def test_results_are_recorded_on_the_session_for_the_next_turn() -> None:
    agent, _, _ = build()
    session = SessionState(session_id="t")
    await collect(agent, "leather boots", session)

    assert session.shown[:3] == ["item-0", "item-1", "item-2"]
    assert session.turn_number == 1


# --- the graph is a cold start like any other -------------------------------


def test_the_graph_is_built_before_any_turn() -> None:
    """The lazy langgraph import costs ~800 ms and was landing inside turn one.

    Same shape as the CLIP encoder cold start, and the same remedy: pay it at
    startup, where it reads as startup rather than as a slow model. It took
    the first Speak of a session from 1,376 ms down to 437 ms.
    """
    agent, _, _ = build()
    assert agent._graph is None, "lazy until something asks"
    elapsed = agent.warm()
    assert agent._graph is not None
    assert elapsed >= 0.0
    assert agent.warm() < 0.01, "already built, so the second call is free"


@pytest.mark.asyncio
async def test_warming_does_not_change_what_a_turn_does() -> None:
    """A warm-up that altered behaviour would be hiding a cost, not moving it."""
    cold, _, _ = build()
    warm, _, _ = build()
    warm.warm()

    cold_events = [type(e).__name__ for e in await collect(cold, "leather boots")]
    warm_events = [type(e).__name__ for e in await collect(warm, "leather boots")]
    assert cold_events == warm_events
