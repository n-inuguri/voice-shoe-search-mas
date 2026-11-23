"""V0 and V1 against the shared interface, with a fake searcher and fake LLM.

These run without model weights or the catalogue: the point is that both
variants are driven identically, which is what lets one harness compare them.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from shoesearch.agents.interface import (
    Architecture,
    Done,
    DoneReason,
    SessionState,
    ShowResults,
    Speak,
    Utterance,
    collect,
)
from shoesearch.agents.v0_pipeline import (
    Intent,
    Slots,
    V0Pipeline,
    Vocabulary,
    _words_and_breaks,
    classify,
    extract_slots,
    slot_key,
    wants_reset,
)
from shoesearch.agents.v1_agent import V1Agent, parse_tool_call
from shoesearch.llm.router import FakeLLM, ModelRouter, Usage
from shoesearch.retrieval.search import SearchHit, SearchResult

VOCAB = Vocabulary.from_values(
    categories=["Shoes", "Boots", "Sandals", "Slippers"],
    sub_categories=["Ankle", "Heels", "Oxfords", "Sneakers and Athletic Shoes"],
    genders=["Men", "Women", "Girls", "Boys"],
    materials=["Leather", "Suede", "Synthetic", "Patent Leather"],
    closures=["Lace up", "Zipper", "Slip-On", "Buckle"],
)


class FakeTools:
    """Records queries and returns a deterministic page of hits."""

    def __init__(self, count: int = 3) -> None:
        self.count = count
        self.text_queries: list[str] = []
        self.similar_queries: list[str] = []
        self.known_items = {"item-001", "item-002", "item-003"}

    def _page(self, strategy: str) -> SearchResult:
        hits = [
            SearchHit(item_id=f"item-{i + 1:03d}", score=1.0 - i * 0.1, rank=i + 1)
            for i in range(self.count)
        ]
        return SearchResult(hits=hits, model="fake", strategy=strategy)

    def search_text(self, text: str, top_k: int = 10, exclude: Sequence[str] = ()) -> SearchResult:
        self.text_queries.append(text)
        return self._page("text_to_image")

    def search_similar(self, item_id: str, top_k: int = 10) -> SearchResult:
        if item_id not in self.known_items:
            raise KeyError(item_id)
        self.similar_queries.append(item_id)
        return self._page("image_to_image")

    def get_item_details(self, item_ids: Sequence[str]) -> dict[str, dict]:
        return {i: {"item_id": i} for i in item_ids}


@pytest.fixture
def session() -> SessionState:
    return SessionState(session_id="s1")


# --- the interface itself -------------------------------------------------


def test_both_variants_satisfy_the_protocol() -> None:
    v0 = V0Pipeline(FakeTools(), VOCAB)
    v1 = V1Agent(FakeTools(), ModelRouter.with_fake())
    assert isinstance(v0, Architecture)
    assert isinstance(v1, Architecture)


def test_show_results_exposes_ranks_for_success_at_k() -> None:
    """I1: the harness needs ranks, which the original sketch did not carry."""
    event = ShowResults(
        hits=[SearchHit("a", 0.9, 1), SearchHit("b", 0.8, 2)], strategy="text_to_image"
    )
    assert event.item_ids == ["a", "b"]
    assert event.rank_of("b") == 2
    assert event.rank_of("missing") is None


def test_done_distinguishes_success_from_running_out_of_turns() -> None:
    assert Done(DoneReason.SATISFIED).reason is not Done(DoneReason.TURN_LIMIT).reason


def test_session_state_tracks_shown_items_without_duplicates(session: SessionState) -> None:
    hits = [SearchHit("a", 0.9, 1), SearchHit("b", 0.8, 2)]
    session.record_results(hits)
    session.record_results([SearchHit("b", 0.7, 1), SearchHit("c", 0.6, 2)])
    assert session.shown == ["a", "b", "c"]


def test_liking_an_item_clears_a_previous_dislike(session: SessionState) -> None:
    session.dislike("a")
    session.like("a")
    assert session.liked == ["a"]
    assert session.disliked == []


# --- V0 -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I want black leather boots", Intent.SEARCH),
        ("that's the one", Intent.ACCEPT),
        ("perfect", Intent.ACCEPT),
        ("hi", Intent.GREET),
        ("same but darker", Intent.REFINE),
        ("less chunky please", Intent.REFINE),
        ("no, not those", Intent.REJECT),
        ("", Intent.UNKNOWN),
    ],
)
def test_v0_intent_rules(text: str, expected: Intent) -> None:
    assert classify(text) is expected


def test_v0_fills_slots_from_the_catalogue_vocabulary() -> None:
    slots = extract_slots("black leather ankle boots for women", VOCAB)
    assert slots.colour == "black"
    assert slots.material == "Leather"
    assert slots.sub_category == "Ankle"
    assert slots.gender == "Women"


def test_v0_prefers_the_longest_vocabulary_match() -> None:
    slots = extract_slots("sneakers and athletic shoes", VOCAB)
    assert slots.sub_category == "Sneakers and Athletic Shoes"


def test_v0_does_not_read_the_same_words_as_two_slots() -> None:
    """ "with a lace up" is a closure, not a request for lace.

    Regression: tables were matched independently, so "lace up" filled
    ``closure`` and "lace" filled ``material`` from the same two words, and V0
    searched for lace-made shoes on 16 of the scripted shopper's 179 turns.
    """
    vocab = Vocabulary.from_values(closures=["Lace up", "Ankle Strap"], materials=["Lace"])
    assert extract_slots("with a lace up", vocab).filled() == {"closure": "Lace up"}
    # The word alone, with nothing longer claiming it, still fills the slot.
    assert extract_slots("in lace", vocab).filled() == {"material": "Lace"}


def test_v0_keeps_a_category_its_sub_category_genuinely_belongs_to() -> None:
    """ "Boat Shoes" contains "Shoes" and really is in it -- unlike "Lace up".

    The difference is read from the catalogue hierarchy, not hard-coded: the
    contained category survives only where it is the sub-category's recorded
    parent.
    """
    vocab = Vocabulary.from_values(
        categories=["Shoes", "Boots"],
        sub_categories=["Boat Shoes", "Ankle"],
        sub_category_parents={"boat shoes": ("shoes",)},
    )
    assert extract_slots("boat shoes", vocab).filled() == {
        "sub_category": "Boat Shoes",
        "category": "Shoes",
    }

    # Same spelling, wrong parent: the catalogue says this one is not in Shoes,
    # so the overlap is a coincidence and the category is dropped.
    mislabelled = Vocabulary.from_values(
        categories=["Shoes", "Boots"],
        sub_categories=["Boat Shoes"],
        sub_category_parents={"boat shoes": ("boots",)},
    )
    assert extract_slots("boat shoes", mislabelled).filled() == {"sub_category": "Boat Shoes"}


def test_v0_matches_a_hyphenated_catalogue_value() -> None:
    """The shopper says "slip-on" or "slip on"; the catalogue says "Slip-On".

    Regression: the text had punctuation stripped and the vocabulary did not,
    so every hyphenated value was unmatchable. Nine real catalogue values were
    affected, costing 17.3% of the scripted shopper's turns *with a perfect
    transcript*. "with a slip-on" alone is 17 of 179 turns, and it silently
    produced no closure at all.
    """
    for spoken in ("with a slip-on", "with a slip on", "with a Slip-On."):
        assert extract_slots(spoken, VOCAB).closure == "Slip-On", spoken


def test_v0_punctuation_cannot_drift_between_text_and_vocabulary() -> None:
    """Both sides go through ``slot_key``, which is the only reason they agree."""
    vocab = Vocabulary.from_values(closures=["T-Strap"], materials=["Full-grain leather"])
    assert extract_slots("a t-strap in full-grain leather", vocab).closure == "T-Strap"
    assert extract_slots("a t strap in full grain leather", vocab).material == (
        "Full-grain leather"
    )


def test_v0_slot_query_is_readable() -> None:
    slots = Slots(colour="black", material="Leather", sub_category="Ankle", gender="Women")
    assert slots.as_query() == "black Leather Ankle for women"


def test_v0_merge_keeps_earlier_slots() -> None:
    merged = Slots(category="Boots", colour="black").merge(Slots(colour="brown"))
    assert merged.category == "Boots"
    assert merged.colour == "brown"


async def test_v0_searches_and_shows(session: SessionState) -> None:
    tools = FakeTools()
    events = await collect(
        V0Pipeline(tools, VOCAB).respond(session, Utterance("black leather boots"))
    )
    assert isinstance(events[0], Speak)
    assert isinstance(events[1], ShowResults)
    assert events[1].item_ids == ["item-001", "item-002", "item-003"]
    assert tools.text_queries == ["black Leather Boots"]


async def test_v0_asks_rather_than_searching_on_an_empty_utterance(session: SessionState) -> None:
    tools = FakeTools()
    events = await collect(V0Pipeline(tools, VOCAB).respond(session, Utterance("hmm, dunno")))
    assert len(events) == 1
    assert isinstance(events[0], Speak)
    assert tools.text_queries == []


async def test_v0_accepts_and_finishes(session: SessionState) -> None:
    events = await collect(V0Pipeline(FakeTools(), VOCAB).respond(session, Utterance("perfect")))
    assert isinstance(events[-1], Done)
    assert events[-1].reason is DoneReason.SATISFIED


async def test_v0_carries_slots_across_a_refinement(session: SessionState) -> None:
    """The conventional pipeline's one real strength: sticky slots."""
    v0 = V0Pipeline(tools := FakeTools(), VOCAB)
    await collect(v0.respond(session, Utterance("black leather boots")))
    await collect(v0.respond(session, Utterance("more like suede instead")))
    assert tools.text_queries[-1] == "black Suede Boots"


async def test_v0_is_stuck_on_feedback_that_names_no_slot(session: SessionState) -> None:
    """Documents the known weakness rather than hiding it."""
    v0 = V0Pipeline(tools := FakeTools(), VOCAB)
    await collect(v0.respond(session, Utterance("black leather boots")))
    await collect(v0.respond(session, Utterance("same but less chunky")))
    assert tools.text_queries[-1] == "black Leather Boots"  # unchanged: "chunky" is not a slot


async def test_v0_keeps_slots_on_a_refinement_that_names_no_keyword(
    session: SessionState,
) -> None:
    """D18. This exact exchange used to return sneakers after ankle boots.

    "something with a zipper" matches none of REFINE_PATTERNS, so the old rule
    read it as a fresh search and discarded the earlier slots. A conventional
    pipeline keeps what it was told until it is overwritten or reset.
    """
    v0 = V0Pipeline(tools := FakeTools(), VOCAB)
    await collect(v0.respond(session, Utterance("black leather ankle boots for women")))
    await collect(v0.respond(session, Utterance("something with a zipper")))
    query = tools.text_queries[-1]
    assert "Zipper" in query  # the new constraint arrived
    # Gender renders as "for women", hence the case-insensitive check.
    for kept in ("black", "leather", "ankle", "women"):
        assert kept in query.lower(), f"{kept!r} was dropped from {query!r}"


@pytest.mark.parametrize(
    "text",
    [
        "start over",
        "let's start again",
        "forget that",
        "never mind",
        "actually, I want sandals",
        "show me something completely different",
        "something else",
    ],
)
def test_v0_recognises_an_explicit_reset(text: str) -> None:
    assert wants_reset(text)


@pytest.mark.parametrize(
    "text",
    [
        "something with a zipper",
        "in suede",
        "black leather boots",
        "same but less chunky",
        "do you have those in women's",
    ],
)
def test_v0_does_not_reset_on_an_ordinary_refinement(text: str) -> None:
    assert not wants_reset(text)


async def test_v0_drops_slots_when_asked_to_start_over(session: SessionState) -> None:
    v0 = V0Pipeline(tools := FakeTools(), VOCAB)
    await collect(v0.respond(session, Utterance("black leather ankle boots for women")))
    await collect(v0.respond(session, Utterance("actually, show me suede sandals")))
    query = tools.text_queries[-1]
    assert "Sandals" in query and "Suede" in query
    for dropped in ("Ankle", "Leather", "black"):
        assert dropped not in query, f"{dropped!r} survived a reset in {query!r}"


async def test_v0_stops_at_the_turn_limit(session: SessionState) -> None:
    v0 = V0Pipeline(FakeTools(), VOCAB, max_turns=2)
    await collect(v0.respond(session, Utterance("boots")))
    events = await collect(v0.respond(session, Utterance("boots")))
    assert isinstance(events[-1], Done)
    assert events[-1].reason is DoneReason.TURN_LIMIT


# --- V1 -------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        '{"tool": "search_text", "query": "red heels"}',
        '```json\n{"tool": "search_text", "query": "red heels"}\n```',
        'Sure! {"tool": "search_text", "query": "red heels"} Hope that helps.',
        '{"name": "search_text", "arguments": {"query": "red heels"}}',
    ],
)
def test_v1_parses_messy_tool_calls(raw: str) -> None:
    call = parse_tool_call(raw)
    assert call is not None
    assert call.tool == "search_text"
    assert call.arguments["query"] == "red heels"


def test_v1_returns_none_when_there_is_no_json() -> None:
    assert parse_tool_call("I think you want red heels.") is None


async def test_v1_runs_the_chosen_tool(session: SessionState) -> None:
    router = ModelRouter(
        {"default": FakeLLM(['{"tool": "search_text", "query": "red heels"}', "Here are some."])}
    )
    tools = FakeTools()
    events = await collect(V1Agent(tools, router).respond(session, Utterance("red heels")))

    assert tools.text_queries == ["red heels"]
    assert isinstance(events[0], Speak)
    assert events[0].text == "Here are some."
    assert isinstance(events[1], ShowResults)
    assert events[1].strategy == "v1_search_text"


async def test_v1_can_call_image_to_image(session: SessionState) -> None:
    router = ModelRouter(
        {"default": FakeLLM(['{"tool": "search_similar", "item_id": "item-002"}', "Like these."])}
    )
    tools = FakeTools()
    await collect(V1Agent(tools, router).respond(session, Utterance("more like that one")))
    assert tools.similar_queries == ["item-002"]


async def test_v1_falls_back_when_the_model_emits_prose(session: SessionState) -> None:
    router = ModelRouter({"default": FakeLLM(["I'd search for red heels", "Here you go."])})
    tools = FakeTools()
    agent = V1Agent(tools, router)
    await collect(agent.respond(session, Utterance("red heels please")))

    assert agent.fallbacks == 1
    assert tools.text_queries == ["red heels please"]


async def test_v1_survives_a_hallucinated_item_id(session: SessionState) -> None:
    router = ModelRouter(
        {"default": FakeLLM(['{"tool": "search_similar", "item_id": "item-999"}', "Found some."])}
    )
    tools = FakeTools()
    agent = V1Agent(tools, router)
    events = await collect(agent.respond(session, Utterance("like that one")))

    assert agent.fallbacks == 1
    assert isinstance(events[1], ShowResults)
    assert events[1].item_ids  # it still showed something


async def test_v1_routes_every_model_call(session: SessionState) -> None:
    """D11/D10: calls and tokens must be attributable per turn."""
    router = ModelRouter({"default": FakeLLM(['{"tool": "search_text", "query": "boots"}', "Ok."])})
    await collect(V1Agent(FakeTools(), router).respond(session, Utterance("boots")))

    assert router.call_count == 2
    usage = Usage.from_calls(router.calls)
    assert usage.by_purpose == {"v1_tool_choice": 1, "v1_reply": 1}
    assert usage.total_tokens > 0


async def test_v1_speaks_and_shows_together(session: SessionState) -> None:
    """V1 has nothing to say before it has searched; V2 exists to fix that."""
    router = ModelRouter({"default": FakeLLM(['{"tool": "search_text", "query": "boots"}', "Ok."])})
    events = await collect(V1Agent(FakeTools(), router).respond(session, Utterance("boots")))
    assert [type(e) for e in events[:2]] == [Speak, ShowResults]


def test_router_rejects_an_unknown_default() -> None:
    with pytest.raises(KeyError):
        ModelRouter({"a": FakeLLM()}, default="b")


def test_router_needs_a_backend() -> None:
    with pytest.raises(ValueError, match="at least one backend"):
        ModelRouter({})


# --- negation (D31): what was ruled out is not what was asked for ----------


def test_a_negated_value_is_not_treated_as_a_request() -> None:
    """The defect the LLM shopper surfaced, on 24.6% of pilot turns.

    Material is single-valued, so the rejected word did not merely add noise:
    it *overwrote* the wanted one and the shopper got exactly what they ruled
    out, with no error anywhere.
    """
    slots = extract_slots("I'm looking for leather, not suede", VOCAB)
    assert slots.material == "Leather"


def test_a_negation_ends_at_a_clause_boundary() -> None:
    """Otherwise one 'not' swallows everything the shopper asks for after it."""
    slots = extract_slots("I want women's sizes, not girls', and leather boots", VOCAB)
    assert slots.gender == "Women"
    assert slots.category == "Boots"
    assert slots.material == "Leather"


def test_or_continues_a_negation_rather_than_ending_it() -> None:
    """'not leather or suede' rejects both; stopping at 'or' would keep suede."""
    slots = extract_slots("something in synthetic, not leather or suede", VOCAB)
    assert slots.material == "Synthetic"


@pytest.mark.parametrize(
    "utterance",
    [
        "I'd prefer something without a buckle",
        "show me slip-on instead of buckle",
        "anything rather than buckle",
        "no buckle please",
    ],
)
def test_every_negation_cue_suppresses_what_follows(utterance: str) -> None:
    assert extract_slots(utterance, VOCAB).closure != "Buckle"


def test_a_plain_request_is_untouched_by_the_negation_pass() -> None:
    """The fix must not cost anything on sentences with no negation in them."""
    slots = extract_slots("black leather ankle boots for women with a zipper", VOCAB)
    assert slots.category == "Boots"
    assert slots.sub_category == "Ankle"
    assert slots.gender == "Women"
    assert slots.material == "Leather"
    assert slots.closure == "Zipper"


def test_a_sentence_break_ends_a_negation() -> None:
    slots = extract_slots("not mid-calf. Can you show me ankle boots in suede?", VOCAB)
    assert slots.sub_category == "Ankle"
    assert slots.material == "Suede"


def test_the_scoping_tokeniser_cannot_drift_from_the_matching_one() -> None:
    """Two views of the same words, kept honest against each other.

    Scoping needs the punctuation that ``slot_key`` throws away, so there are
    two tokenisers. If their word lists ever disagree, the negated ranges
    point at the wrong words and suppress the wrong slots.
    """
    for text in [
        "I'm looking for leather, not deerskin!",
        "women's sizes -- not girls'; mid-calf boots",
        "no  extra   spaces, surely?",
        "Slip-On, T-Strap or full-grain leather",
    ]:
        assert _words_and_breaks(text)[0] == slot_key(text).split()


def test_a_negation_with_nothing_after_it_is_harmless() -> None:
    assert extract_slots("leather, not", VOCAB).material == "Leather"
