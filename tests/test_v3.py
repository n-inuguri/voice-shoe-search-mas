"""V3 specialist team: the first variant that can change what is retrieved.

What is pinned here is the mechanism, not the plumbing. V2 tied the single
agent on 60 of 60 sessions because its talker never touched retrieval, so for
V3 the questions that matter are: can the retrieval agent actually reach S1
composition, does the critic's rejection change the next search, and are the
retries bounded. A team that cannot do the first cannot beat V1, and a team
that cannot do the third is the error-amplification failure the topology is
meant to avoid.
"""

from __future__ import annotations

import pytest

from shoesearch.agents.interface import SessionState, ShowResults, Speak, Utterance
from shoesearch.agents.v3_specialist_team import DEFAULT_ROLES, ROLES, V3SpecialistTeam
from shoesearch.llm.router import FakeLLM, ModelRouter
from shoesearch.retrieval.search import SearchHit, SearchResult
from shoesearch.tracing import SpanKind, Tracer

TALK = "Let me look for leather boots for you."
INTENT_REFINE = '{"intent": "refine", "refers_to": "item-0", "attributes": ["suede"]}'
INTENT_NEW = '{"intent": "new_search", "refers_to": null, "attributes": ["leather"]}'
PREFERENCE = "Wants leather boots for women; has ruled out suede."
COMPOSED = '{"tool": "search_composed", "item_id": "item-0", "feedback": "in suede"}'
TEXT_SEARCH = '{"tool": "search_text", "query": "leather boots"}'
APPROVE = '{"approve": true, "wrong": [], "why": ""}'
REJECT = '{"approve": false, "wrong": ["item-0"], "why": "women\'s, they asked for men\'s"}'


class FakeTools:
    """A deterministic page of hits, recording how it was asked."""

    def __init__(self, count: int = 3) -> None:
        self.count = count
        self.text_queries: list[str] = []
        self.similar_to: list[str] = []
        self.composed: list[tuple[str, str]] = []
        self.excludes: list[list[str]] = []
        self.detail_calls: list[list[str]] = []

    def _page(self, strategy: str) -> SearchResult:
        return SearchResult(
            hits=[
                SearchHit(item_id=f"item-{n}", score=1.0 - n / 10, rank=n + 1)
                for n in range(self.count)
            ],
            model="fake",
            strategy=strategy,
        )

    def search_text(self, text: str, top_k: int = 10, exclude=()) -> SearchResult:  # noqa: ANN001
        self.text_queries.append(text)
        self.excludes.append(list(exclude))
        return self._page("fake_text")

    def search_similar(self, item_id: str, top_k: int = 10) -> SearchResult:
        self.similar_to.append(item_id)
        return self._page("fake_similar")

    def search_composed(self, item_id: str, feedback: str, top_k: int = 10, exclude=()) -> SearchResult:  # noqa: ANN001, E501
        self.composed.append((item_id, feedback))
        self.excludes.append(list(exclude))
        return self._page("s1_composition")

    def get_item_details(self, item_ids) -> dict:  # noqa: ANN001
        self.detail_calls.append(list(item_ids))
        return {i: {"gender": "Women", "material": "Leather"} for i in item_ids}


def build(
    talk: str = TALK,
    intent: str = INTENT_NEW,
    preference: str = PREFERENCE,
    retrieval: list[str] | str = TEXT_SEARCH,
    critic: list[str] | str = APPROVE,
    tracer: Tracer | None = None,
    **kwargs,  # noqa: ANN003
) -> tuple[V3SpecialistTeam, FakeTools, ModelRouter]:
    tools = FakeTools()
    as_list = lambda v: v if isinstance(v, list) else [v]  # noqa: E731
    router = ModelRouter(
        {
            "talker": FakeLLM(responses=[talk], name="fake-talker"),
            "intent": FakeLLM(responses=[intent], name="fake-intent"),
            "preference": FakeLLM(responses=[preference], name="fake-preference"),
            "retrieval": FakeLLM(responses=as_list(retrieval), name="fake-retrieval"),
            "critic": FakeLLM(responses=as_list(critic), name="fake-critic"),
        },
        default="retrieval",
        tracer=tracer,
    )
    return V3SpecialistTeam(tools, router, top_k=10, **kwargs), tools, router


async def collect(agent: V3SpecialistTeam, text: str, session: SessionState | None = None) -> list:
    session = session or SessionState(session_id="t")
    return [event async for event in agent.respond(session, Utterance(text=text))]


# --- the mechanism V2 lacked ------------------------------------------------


@pytest.mark.asyncio
async def test_a_refinement_can_reach_s1_composition() -> None:
    """The whole reason to expect V3 to beat V1.

    M1 measured composition as roughly doubling both baselines, and no
    architecture could reach it: V0, V1 and V2 answer "in suede" with another
    text search, discarding the shoe the shopper reacted to.
    """
    agent, tools, _ = build(intent=INTENT_REFINE, retrieval=COMPOSED)
    session = SessionState(session_id="t")
    session.record_results(
        [SearchHit(item_id=f"item-{n}", score=1.0, rank=n + 1) for n in range(3)]
    )

    events = await collect(agent, "that one but in suede", session)

    assert tools.composed == [("item-0", "in suede")], "the base shoe was thrown away"
    assert tools.text_queries == []
    shows = [e for e in events if isinstance(e, ShowResults)]
    assert shows and shows[0].strategy == "v3_search_composed"


@pytest.mark.asyncio
async def test_a_refinement_with_no_named_referent_still_composes() -> None:
    """Shoppers say "that one", not an item id. Without a fallback referent the
    retrieval agent cannot use composition at all, so S1 would stay unreachable
    in exactly the turns it is for."""
    agent, tools, _ = build(
        intent='{"intent": "refine", "refers_to": null, "attributes": []}',
        retrieval='{"tool": "search_composed", "feedback": "in suede"}',
    )
    session = SessionState(session_id="t")
    session.record_results([SearchHit(item_id="item-7", score=1.0, rank=1)])

    await collect(agent, "that one but in suede", session)

    assert tools.composed == [("item-7", "in suede")]


# --- the critic, and the loop it could run away with ------------------------


@pytest.mark.asyncio
async def test_a_rejected_item_is_excluded_from_the_retry() -> None:
    """A critic whose rejection changed nothing would be a call spent on nothing."""
    agent, tools, _ = build(
        retrieval=[TEXT_SEARCH, TEXT_SEARCH],
        critic=[REJECT, APPROVE],
    )
    await collect(agent, "men's leather boots")

    assert len(tools.text_queries) == 2, "the critic did not send it back"
    assert tools.excludes[0] == []
    assert tools.excludes[1] == ["item-0"], "the rejected shoe was searched for again"
    assert agent.rejections == 1


@pytest.mark.asyncio
async def test_retries_are_bounded_by_the_guardrail() -> None:
    """An unbounded critic loop is the error amplification this topology avoids.

    The architecture doc caps it at 2 retries, so a critic that rejects
    everything must still end the turn -- with results, not empty-handed.
    """
    agent, tools, _ = build(
        retrieval=[TEXT_SEARCH] * 6,
        critic=[REJECT] * 6,
        max_critic_retries=2,
    )
    events = await collect(agent, "men's leather boots")

    assert len(tools.text_queries) == 3, "one attempt plus two retries, no more"
    assert any(isinstance(e, ShowResults) for e in events), "a rejected turn still shows something"


@pytest.mark.asyncio
async def test_the_turn_budget_stops_a_slow_retry_loop() -> None:
    agent, tools, _ = build(
        retrieval=[TEXT_SEARCH] * 4, critic=[REJECT] * 4, turn_budget_s=-1.0
    )
    events = await collect(agent, "men's leather boots")

    assert len(tools.text_queries) == 1, "the budget was already spent before any retry"
    assert agent.budget_stops == 1
    assert any(isinstance(e, ShowResults) for e in events)


@pytest.mark.asyncio
async def test_the_critic_judges_ground_truth_not_its_own_impression() -> None:
    """A rejection has to be checkable, so it reads real attributes."""
    agent, tools, _ = build()
    await collect(agent, "men's leather boots")

    assert tools.detail_calls, "the critic never looked up what the shoes actually are"
    assert tools.detail_calls[0][:3] == ["item-0", "item-1", "item-2"]


# --- degrading rather than breaking -----------------------------------------


@pytest.mark.asyncio
async def test_an_unreadable_critic_approves_rather_than_burning_the_budget() -> None:
    agent, tools, _ = build(critic="I think these look fine?")
    events = await collect(agent, "men's leather boots")

    assert len(tools.text_queries) == 1, "a formatting failure spent a retry"
    assert any(isinstance(e, ShowResults) for e in events)
    assert agent.fallbacks == 1


@pytest.mark.asyncio
async def test_an_unparseable_retrieval_agent_still_searches() -> None:
    agent, tools, _ = build(retrieval="maybe boots?")
    events = await collect(agent, "men's leather boots")

    assert tools.text_queries == ["men's leather boots"], "fell back to the raw utterance"
    assert any(isinstance(e, ShowResults) for e in events)


@pytest.mark.asyncio
async def test_a_silent_talker_does_not_cost_the_turn_its_results() -> None:
    agent, _, _ = build(talk="   ")
    events = await collect(agent, "men's leather boots")

    assert isinstance(events[0], Speak), "a fallback line, but still a line"
    assert any(isinstance(e, ShowResults) for e in events)


# --- the premise V2 established, which V3 must not lose ---------------------


@pytest.mark.asyncio
async def test_it_speaks_before_it_shows() -> None:
    agent, _, _ = build()
    events = await collect(agent, "men's leather boots")

    spoke_at = next(n for n, e in enumerate(events) if isinstance(e, Speak))
    showed_at = next(n for n, e in enumerate(events) if isinstance(e, ShowResults))
    assert spoke_at < showed_at


@pytest.mark.asyncio
async def test_the_talker_is_never_shown_the_results() -> None:
    agent, _, router = build()
    await collect(agent, "men's leather boots")

    prompt = router.backend("talker").prompts[0]
    assert "item-0" not in prompt
    assert "do not mention any shoe" in prompt.lower()


# --- accounting across a bigger fan-out -------------------------------------


@pytest.mark.asyncio
async def test_every_specialist_counts_against_the_same_turn() -> None:
    """Five calls on one turn, or the comparison with V1 understates the cost.

    Run on the five-role team deliberately: the shipping V3 has four roles
    (D38), but the accounting claim is strongest at the widest fan-out, and
    `V3-full` is what the pilot and the ablation reference were measured on.
    """
    agent, _, router = build(roles=frozenset(ROLES))
    await collect(agent, "men's leather boots")

    purposes = [c.purpose for c in router.calls]
    assert purposes.count("v3_talk") == 1
    assert purposes.count("v3_intent") == 1
    assert purposes.count("v3_preference") == 1
    assert purposes.count("v3_retrieval") == 1
    assert purposes.count("v3_critic") == 1
    assert router.call_count == 5
    assert router.total_tokens > 0


@pytest.mark.asyncio
async def test_every_branch_span_is_parented_to_the_turn() -> None:
    """D20: a shared parent stack cannot survive a fan-out.

    Five roles, for the widest fan-out the architecture can produce.
    """
    tracer = Tracer()
    agent, _, _ = build(tracer=tracer, roles=frozenset(ROLES))

    with tracer.span("turn", SpanKind.TURN) as turn:
        await collect(agent, "men's leather boots")

    model_spans = [s for s in tracer.spans if s.kind is SpanKind.MODEL]
    assert len(model_spans) == 5
    assert all(s.parent_id == turn.span_id for s in model_spans)


# --- state that outlives the turn -------------------------------------------


@pytest.mark.asyncio
async def test_the_preference_summary_persists_for_later_turns() -> None:
    """The only specialist whose output can help a *later* turn -- and the only
    one that can poison one, since an invented constraint here is
    indistinguishable downstream from something the shopper said."""
    agent, _, _ = build()
    session = SessionState(session_id="t")
    await collect(agent, "men's leather boots", session)

    assert session.preference_summary == PREFERENCE
    assert session.shown[:3] == ["item-0", "item-1", "item-2"]


def test_the_graph_is_built_before_any_turn() -> None:
    agent, _, _ = build()
    assert agent._graph is None
    agent.warm()
    assert agent._graph is not None
    assert agent.warm() < 0.01, "already built, so the second call is free"


# --- D37: the critic's verdict has to reach the agent that acts on it -------


@pytest.mark.asyncio
async def test_a_retry_never_composes_from_the_shoe_just_rejected() -> None:
    """The defect that cost V3 the hard band.

    ``refers_to`` was computed once in the intent node and never recomputed,
    and the composed fallback used it blindly. The rejected list was passed as
    ``exclude``, so the bad shoe could not come *back* -- while the search
    still started *from* it, inheriting the error the rejection was about.
    """
    agent, tools, _ = build(
        intent=INTENT_REFINE,  # refers_to = item-0
        retrieval=['{"tool": "search_composed", "feedback": "in suede"}'] * 3,
        critic=[REJECT, APPROVE],  # REJECT names item-0
    )
    session = SessionState(session_id="t")
    session.record_results(
        [SearchHit(item_id=f"item-{n}", score=1.0, rank=n + 1) for n in range(3)]
    )

    await collect(agent, "that one but in suede", session)

    assert len(tools.composed) == 2, "the critic did not send it back"
    assert tools.composed[0][0] == "item-0"
    assert tools.composed[1][0] != "item-0", "composed again from the rejected shoe"
    assert tools.composed[1][0] == "item-1", "should move to the best surviving shoe"


@pytest.mark.asyncio
async def test_with_every_shown_shoe_rejected_it_searches_afresh() -> None:
    """Nothing left to refine from, so refine from nothing.

    A fresh text search is the recovery V1 gets for free each turn, and whose
    absence is why V3's specialists exploit well and recover badly.
    """
    agent, tools, _ = build(
        intent=INTENT_REFINE,
        retrieval=['{"tool": "search_composed", "feedback": "in suede"}'] * 3,
        critic=[
            '{"approve": false, "wrong": ["item-0", "item-1", "item-2"], "why": "all wrong"}',
            APPROVE,
        ],
    )
    session = SessionState(session_id="t")
    session.record_results(
        [SearchHit(item_id=f"item-{n}", score=1.0, rank=n + 1) for n in range(3)]
    )

    await collect(agent, "that one but in suede", session)

    assert len(tools.composed) == 1, "it kept composing with no valid base"
    assert tools.text_queries == ["that one but in suede"], "did not fall back to a fresh search"


@pytest.mark.asyncio
async def test_the_retrieval_agent_is_told_what_was_rejected() -> None:
    """An agent cannot honour a verdict it is never shown."""
    agent, _, router = build(
        retrieval=[TEXT_SEARCH, TEXT_SEARCH], critic=[REJECT, APPROVE]
    )
    await collect(agent, "men's leather boots")

    retry_prompt = router.backend("retrieval").prompts[1]
    assert "item-0" in retry_prompt
    assert "do not build on these" in retry_prompt.lower()


# --- the ablation -----------------------------------------------------------
#
# D36 and D37 both end at the same question: which of the five roles does the
# work. A role is switched off by replacing it with the cheapest sensible
# default, not by deleting its output, so each lesion asks "does this model
# call beat a heuristic" rather than "does the team survive losing this". Only
# the first question has an answer anyone can act on.
#
# These tests pin what each lesion *is*. Whether a lesion costs accuracy is a
# question for the harness, not for pytest.


def purposes(router: ModelRouter) -> list[str]:
    return [call.purpose for call in router.calls]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("role", "purpose"),
    [
        ("talker", "v3_talk"),
        ("intent", "v3_intent"),
        ("preference", "v3_preference"),
        ("retrieval", "v3_retrieval"),
        ("critic", "v3_critic"),
    ],
)
async def test_switching_a_role_off_removes_exactly_its_model_call(
    role: str, purpose: str
) -> None:
    """The ablation must remove the call, not merely ignore the answer.

    A lesion that still pays for the call measures nothing about cost, and
    cost is half of what the ablation is for: a role whose removal costs no
    accuracy is pure overhead only if removing it actually stops the spend.
    """
    all_roles = {"talker", "intent", "preference", "retrieval", "critic"}
    agent, _, router = build(roles=frozenset(all_roles - {role}))

    await collect(agent, "men's leather boots")

    assert purpose not in purposes(router), f"{role} still called the model"
    assert purposes(router), "the lesion silenced the whole team"


@pytest.mark.asyncio
async def test_a_full_team_calls_all_five() -> None:
    """The control for the test above: without a lesion, every role spends."""
    agent, _, router = build(roles=frozenset(ROLES))
    await collect(agent, "men's leather boots")
    assert set(purposes(router)) == {
        "v3_talk",
        "v3_intent",
        "v3_preference",
        "v3_retrieval",
        "v3_critic",
    }


@pytest.mark.asyncio
async def test_a_lesioned_turn_still_shows_results_and_speaks() -> None:
    """Every ablation must produce a usable turn.

    A lesion that breaks the interface would score zero for a reason that has
    nothing to do with the role, and the run would look like a finding.
    """
    for role in ("talker", "intent", "preference", "retrieval", "critic"):
        others = {"talker", "intent", "preference", "retrieval", "critic"} - {role}
        agent, _, _ = build(roles=frozenset(others))
        events = await collect(agent, "men's leather boots")
        assert any(isinstance(e, Speak) for e in events), f"no-{role} went silent"
        assert any(isinstance(e, ShowResults) for e in events), f"no-{role} showed nothing"


@pytest.mark.asyncio
async def test_a_muted_talker_still_speaks_without_a_model() -> None:
    """Time to first event is measured from the Speak, so losing it would make
    the no-talker lesion look like a latency result."""
    agent, _, router = build(roles=frozenset({"intent", "preference", "retrieval", "critic"}))
    events = await collect(agent, "men's leather boots")
    spoken = [e for e in events if isinstance(e, Speak)]
    assert len(spoken) == 1
    assert spoken[0].text == "Let me find those for you."
    assert "v3_talk" not in purposes(router)


@pytest.mark.asyncio
async def test_without_the_critic_there_is_no_retry_cycle() -> None:
    """The critic ablation is the only one that changes the topology.

    With the critic off, ``retrieve`` goes straight to END, so a turn is
    exactly one search however wrong it is. That is the mechanism being
    removed, and there is no heuristic stand-in for an opinion.
    """
    agent, tools, router = build(
        retrieval=[TEXT_SEARCH, TEXT_SEARCH],
        critic=[REJECT, APPROVE],
        roles=frozenset({"talker", "intent", "preference", "retrieval"}),
    )
    await collect(agent, "men's leather boots")

    assert purposes(router).count("v3_retrieval") == 1, "retrieval ran twice with no critic"
    assert len(tools.text_queries) == 1
    assert agent.rejections == 0


@pytest.mark.asyncio
async def test_without_the_retrieval_agent_every_turn_is_a_fresh_text_search() -> None:
    """The lesion that matters most, and the one with a prediction attached.

    V3's claim to an accuracy gain is that it can reach S1 composition. The
    first pilot suggested composing from a *retrieved* base is what cost it the
    hard band (D37), because the base inherits whatever the earlier search got
    wrong. Switching the retrieval agent off replaces the strategy choice with
    V1's strategy -- a fresh text search every turn -- with the other four
    specialists intact. If that scores better than the full team, composition
    in situ is a liability rather than the mechanism.
    """
    agent, tools, _ = build(
        intent=INTENT_REFINE,
        retrieval=COMPOSED,
        roles=frozenset({"talker", "intent", "preference", "critic"}),
    )
    session = SessionState(session_id="t")
    session.record_results(
        [SearchHit(item_id=f"item-{n}", score=1.0, rank=n + 1) for n in range(3)]
    )

    events = await collect(agent, "that one but in suede", session)

    assert tools.composed == [], "the lesion still reached S1"
    assert tools.text_queries == ["that one but in suede"]
    shows = [e for e in events if isinstance(e, ShowResults)]
    assert shows and shows[0].strategy == "v3_search_text"


@pytest.mark.asyncio
async def test_without_the_intent_agent_a_refinement_means_the_top_shoe() -> None:
    """The heuristic the model path already falls back to on a bad reply: if
    something is shown, they are refining, and they mean the one at the top."""
    agent, tools, _ = build(
        retrieval=COMPOSED,
        roles=frozenset({"talker", "preference", "retrieval", "critic"}),
    )
    session = SessionState(session_id="t")
    session.record_results(
        [SearchHit(item_id=f"item-{n}", score=1.0, rank=n + 1) for n in range(3)]
    )

    await collect(agent, "that one but in suede", session)

    assert tools.composed == [("item-0", "in suede")], "lost the referent entirely"


@pytest.mark.asyncio
async def test_without_the_preference_agent_downstream_sees_nothing_recorded() -> None:
    """The ablation to read most carefully.

    Neither the retrieval nor the critic prompt carries conversation history,
    so switching the summariser off removes the team's only cross-turn memory
    rather than just a model call. A loss here says the summary matters, not
    that summarising needs a model.
    """
    agent, _, router = build(roles=frozenset({"talker", "intent", "retrieval", "critic"}))
    session = SessionState(session_id="t")

    await collect(agent, "men's leather boots", session)

    assert "(not recorded)" in router.backend("retrieval").prompts[0]
    assert "(not recorded)" in router.backend("critic").prompts[0]
    assert session.preference_summary in ("", None)


def test_an_ablation_is_named_for_the_role_it_drops() -> None:
    """The run file has to say which lesion produced it. Naming it after the
    role is what lets five result files be paired without a side note."""
    shipping, _, _ = build()
    assert shipping.name == "V3", "the default is the four-role team (D38)"

    full, _, _ = build(roles=frozenset(ROLES))
    assert full.name == "V3-full", "the five-role team keeps a name of its own"

    lesion, _, _ = build(roles=frozenset({"talker", "intent", "preference", "retrieval"}))
    assert lesion.name == "V3-no-critic"

    two, _, _ = build(roles=frozenset({"intent", "preference", "retrieval"}))
    assert two.name == "V3-no-talker-critic", "names must follow the turn order, not set order"


def test_an_unknown_role_is_refused() -> None:
    """A typo must not silently produce a full team wearing a lesion's name."""
    with pytest.raises(ValueError, match="unknown roles"):
        build(roles=frozenset({"talker", "critick"}))


# --- D38: what V3 ships with ------------------------------------------------


@pytest.mark.asyncio
async def test_the_shipping_team_has_four_roles_and_no_intent_agent() -> None:
    """D38. The ablation measured the intent agent as free -- identical at k=5,
    nominally ahead at k=1 -- for 7.3 model calls a session, so it is defaulted
    off. Its heuristic replacement is what the model path already fell back to
    on an unreadable reply.
    """
    agent, _, router = build()

    assert agent.roles == DEFAULT_ROLES
    assert agent.ablated == frozenset({"intent"})

    await collect(agent, "men's leather boots")

    spent = [c.purpose for c in router.calls]
    assert "v3_intent" not in spent
    assert sorted(spent) == ["v3_critic", "v3_preference", "v3_retrieval", "v3_talk"]


@pytest.mark.asyncio
async def test_the_shipping_team_still_reaches_s1_without_an_intent_agent() -> None:
    """The role V3 exists for must survive losing the agent that fed it.

    ``refers_to`` is what makes composed search reachable, and the intent agent
    was its only producer. If defaulting that agent off cost S1, D38 would be
    deleting the team's reason to exist rather than three calls of overhead.
    """
    agent, tools, _ = build(retrieval=COMPOSED)
    session = SessionState(session_id="t")
    session.record_results(
        [SearchHit(item_id=f"item-{n}", score=1.0, rank=n + 1) for n in range(3)]
    )

    events = await collect(agent, "that one but in suede", session)

    assert tools.composed == [("item-0", "in suede")]
    shows = [e for e in events if isinstance(e, ShowResults)]
    assert shows and shows[0].strategy == "v3_search_composed"


def test_the_five_role_team_is_still_reachable_for_reproducibility() -> None:
    """Every number on the record was measured on five roles. Defaulting the
    intent agent off must not make the pilot and the ablation reference
    unreproducible, so the full team keeps a name."""
    full, _, _ = build(roles=frozenset(ROLES))
    assert full.name == "V3-full"
    assert full.ablated == frozenset()
