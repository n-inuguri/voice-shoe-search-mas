"""Tool parity: the menu every architecture takes its tools from.

The reason this is a test file and not a detail: V3's retrieval agent could
reach S1 and V1 could not, so any gap between them confounded "a team of
specialists" with "a better toolbox". The tool set is not a property of an
architecture -- nothing stops a single agent having four tools -- so the
comparison is only about architecture if the menu is the same (D42).
"""

from __future__ import annotations

import pytest

from shoesearch.agents.interface import SessionState
from shoesearch.agents.toolmenu import (
    ALL_TOOLS,
    DEFAULT_TOOLS,
    REFINEMENT_TOOLS,
    SEARCH_ONLY,
    TOOL_MENU,
    base_item,
    menu_text,
    run_tool,
)
from shoesearch.agents.v1_agent import V1Agent
from shoesearch.agents.v2_talker_reasoner import V2TalkerReasoner
from shoesearch.agents.v3_specialist_team import V3SpecialistTeam
from shoesearch.llm.router import FakeLLM, ModelRouter
from shoesearch.retrieval.search import SearchHit, SearchResult


class FakeTools:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.pages: list[tuple] = []

    def _page(self) -> SearchResult:
        return SearchResult(
            hits=[SearchHit(item_id=f"item-{n}", score=1.0, rank=n + 1) for n in range(3)],
            model="fake",
            strategy="fake",
        )

    def search_text(self, text: str, top_k: int = 10, exclude=()) -> SearchResult:  # noqa: ANN001
        self.calls.append(("search_text", text, tuple(exclude)))
        return self._page()

    def search_similar(self, item_id: str, top_k: int = 10) -> SearchResult:
        self.calls.append(("search_similar", item_id))
        return self._page()

    def search_composed(self, item_id, feedback, top_k=10, exclude=()) -> SearchResult:  # noqa: ANN001
        self.calls.append(("search_composed", item_id, feedback, tuple(exclude)))
        return self._page()

    def search_rewritten(self, item_id, feedback, top_k=10, exclude=()) -> SearchResult:  # noqa: ANN001
        self.calls.append(("search_rewritten", item_id, feedback, tuple(exclude)))
        return self._page()

    def search_relevance(self, item_id, feedback, shown=(), top_k=10, exclude=()) -> SearchResult:  # noqa: ANN001
        # Recorded in the same shape as the other refinement tools so the
        # shared assertions stay shared; the page it judged goes beside them.
        self.calls.append(("search_relevance", item_id, feedback, tuple(exclude)))
        self.pages.append(tuple(shown))
        return self._page()

    def get_item_details(self, item_ids) -> dict:  # noqa: ANN001
        return {i: {} for i in item_ids}


def session_with_shown(*item_ids: str) -> SessionState:
    s = SessionState(session_id="t")
    s.record_results([SearchHit(item_id=i, score=1.0, rank=n + 1) for n, i in enumerate(item_ids)])
    return s


# --- the parity claim itself ------------------------------------------------


def test_parity_is_reachable_for_every_architecture() -> None:
    """The one assertion this whole file exists for. If these drift, a
    V1-versus-V3 number is partly about tools and nobody reading it can tell.

    The shipped defaults are no longer equal (D43: V1 and V2 declined the
    refinement tools), so what has to hold is that parity is still *available*
    -- which is what ``V1-full`` and ``V2-full`` exist for."""
    tools = FakeTools()
    router = ModelRouter({"x": FakeLLM(responses=["{}"])}, default="x")

    v1 = V1Agent(tools, router, tool_names=ALL_TOOLS)
    v2 = V2TalkerReasoner(tools, router, tool_names=ALL_TOOLS)
    v3 = V3SpecialistTeam(tools, router)

    assert set(v1.tool_names) == set(v2.tool_names) == set(v3.tool_names) == set(ALL_TOOLS)


def test_v1_and_v2_ship_with_the_same_menu_as_each_other() -> None:
    """V2's claim over V1 is latency (D43). Give the two different toolboxes
    and that comparison stops being about the talker-reasoner split."""
    tools, router = FakeTools(), ModelRouter({"x": FakeLLM(responses=["{}"])}, default="x")
    assert set(V1Agent(tools, router).tool_names) == set(V2TalkerReasoner(tools, router).tool_names)
    assert set(V1Agent(tools, router).tool_names) == set(DEFAULT_TOOLS)


def test_a_variant_is_named_for_the_tools_it_actually_holds() -> None:
    """A run file that recorded a four-tool agent as "V1" would be
    unreadable a month later, so the name is derived, never passed."""
    tools, router = FakeTools(), ModelRouter({"x": FakeLLM(responses=["{}"])}, default="x")
    assert V1Agent(tools, router).name == "V1"
    assert V1Agent(tools, router, tool_names=SEARCH_ONLY).name == "V1"
    assert V1Agent(tools, router, tool_names=ALL_TOOLS).name == "V1-full"
    assert V2TalkerReasoner(tools, router, tool_names=ALL_TOOLS).name == "V2-full"
    assert V1Agent(tools, router, tool_names=("search_text",)).name == "V1-text"


def test_the_menu_text_lists_what_was_offered_and_nothing_else() -> None:
    assert "search_composed" not in menu_text(SEARCH_ONLY)
    assert "search_rewritten" not in menu_text(SEARCH_ONLY)
    for name in ALL_TOOLS:
        assert name in menu_text(ALL_TOOLS)


def test_the_menu_does_not_tell_the_model_what_a_tool_costs() -> None:
    """S2 is ~485x S1's latency (D41). Putting that in the menu would push the
    model away from S2 for reasons that are the harness's business, and would
    be a design choice hidden in an adjective."""
    text = menu_text(ALL_TOOLS).lower()
    for word in ("slow", "slower", "fast", "faster", "expensive", "cheap"):
        assert word not in text


def test_an_unknown_tool_name_is_refused_rather_than_silently_dropped() -> None:
    with pytest.raises(ValueError, match="unknown tools"):
        menu_text(["search_text", "search_telepathically"])


# --- the runner -------------------------------------------------------------


@pytest.mark.parametrize("tool", REFINEMENT_TOOLS)
def test_a_refinement_tool_falls_back_to_the_top_shown_shoe(tool: str) -> None:
    """Shoppers say "that one", not an item id. Without this the refinement
    tools are unreachable in exactly the turns they exist for."""
    tools = FakeTools()
    run_tool(tools, tool, {"feedback": "in suede"}, session_with_shown("a", "b"), "that one")
    assert tools.calls == [(tool, "a", "in suede", ())]


@pytest.mark.parametrize("tool", REFINEMENT_TOOLS)
def test_a_refinement_tool_never_builds_on_an_excluded_shoe(tool: str) -> None:
    """D37: refining a shoe that was already rejected inherits the error the
    rejection was about. It cost V3 the hard band once."""
    tools = FakeTools()
    run_tool(
        tools, tool, {"feedback": "in suede"}, session_with_shown("a", "b"), "that one",
        exclude=["a"],
    )
    assert tools.calls == [(tool, "b", "in suede", ("a",))]


def test_s3_judges_the_page_the_shopper_is_reacting_to() -> None:
    """Not ``session.shown``, which accumulates every result of the session.
    Feeding S3 shoes the shopper moved past three turns ago would put them
    in the centroid that decides where the query moves next."""
    tools = FakeTools()
    session = session_with_shown("a", "b")
    session.record_results([SearchHit(item_id="c", score=1.0, rank=1)])
    run_tool(tools, "search_relevance", {"feedback": "in suede"}, session, "that one")
    assert tools.pages == [("c",)]
    assert session.shown == ["a", "b", "c"]


@pytest.mark.parametrize("tool", REFINEMENT_TOOLS)
def test_a_refinement_tool_with_nothing_left_to_build_on_raises(tool: str) -> None:
    """The caller treats this as a tool-call error and searches afresh, which
    is the recovery a fresh text search gives for free."""
    tools = FakeTools()
    with pytest.raises(ValueError, match="no base item|no shown shoe"):
        run_tool(tools, tool, {"feedback": "x"}, session_with_shown("a"), "u", exclude=["a"])


@pytest.mark.parametrize("tool", REFINEMENT_TOOLS)
def test_a_refinement_tool_with_no_feedback_uses_the_utterance(tool: str) -> None:
    tools = FakeTools()
    run_tool(tools, tool, {"item_id": "a"}, session_with_shown("a"), "that one but in suede")
    assert tools.calls[0][2] == "that one but in suede"


def test_search_text_carries_exclusions_through() -> None:
    """A critic's rejection has to survive the one strategy that starts
    afresh, or a rejected shoe comes straight back."""
    tools = FakeTools()
    run_tool(tools, "search_text", {"query": "boots"}, SessionState(session_id="t"), "u",
             exclude=["a"])
    assert tools.calls == [("search_text", "boots", ("a",))]


def test_an_empty_query_is_a_tool_call_error_not_an_empty_search() -> None:
    tools = FakeTools()
    with pytest.raises(ValueError, match="needs a query"):
        run_tool(tools, "search_text", {"query": "  "}, SessionState(session_id="t"), "u")


def test_an_agent_cannot_run_a_tool_it_was_not_offered() -> None:
    """Otherwise ``V1-no-refinement`` would quietly become V1 the moment the
    model guessed a tool name, and the reproducibility the name exists for
    would be gone."""
    tools = FakeTools()
    router = ModelRouter({"x": FakeLLM(responses=["{}"])}, default="x")
    agent = V1Agent(tools, router, tool_names=SEARCH_ONLY)
    from shoesearch.agents.v1_agent import ToolCall

    with pytest.raises(ValueError, match="not offered"):
        agent._run_tool(ToolCall("search_rewritten", {"feedback": "x"}), session_with_shown("a"))


def test_base_item_prefers_what_the_model_actually_named() -> None:
    assert base_item("item-7", session_with_shown("a", "b")) == "item-7"
    assert base_item(None, session_with_shown("a", "b")) == "a"
    assert base_item(None, SessionState(session_id="t")) is None


def test_the_menu_and_the_runner_cover_the_same_tools() -> None:
    """A tool in the menu that the runner cannot run is a guaranteed
    tool-call error, charged to the model as a mistake it did not make."""
    tools = FakeTools()
    session = session_with_shown("a")
    for name in TOOL_MENU:
        run_tool(tools, name, {"query": "boots", "feedback": "in suede"}, session, "u")
    assert len(tools.calls) == len(TOOL_MENU)


# --- S2's model call belongs to whoever chose it ----------------------------


@pytest.mark.asyncio
async def test_s2_bills_its_model_call_to_the_architecture_that_chose_it(
    catalogue,  # noqa: ANN001, ARG001
) -> None:
    """S2 costs a model call, and that call is part of the architecture's cost.

    A rewriter with a router of its own would make S2 look free in exactly the
    rollup the comparison is decided on -- the same mistake as charging the
    simulated shopper's thinking to V0 (D28), arriving from the other side.
    With tool parity this matters doubly: V1 and V3 can both pick S2, so if it
    were free the cheaper architecture would simply be the one that picked it
    more often.
    """
    import numpy as np

    from shoesearch.agents.interface import Utterance
    from shoesearch.agents.tools import CatalogueTools
    from shoesearch.config import Config, ModelSpec
    from shoesearch.retrieval.search import ImageIndex, TextToImageSearcher
    from shoesearch.tracing import Tracer

    class Encoder:
        dim = 4

        def encode_texts(self, texts, batch_size: int = 256):  # noqa: ANN001, ANN202, ARG002
            v = np.ones((len(texts), 4), dtype=np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    index = ImageIndex(np.eye(4, dtype=np.float32), ["a", "b", "c", "d"], model="test")
    searcher = TextToImageSearcher(index, spec, Config())
    searcher.__dict__["encoder"] = Encoder()
    tools = CatalogueTools(index, searcher, Config(), tracer=Tracer())

    router = ModelRouter(
        {
            "agent": FakeLLM(
                responses=[
                    '{"tool": "search_rewritten", "item_id": "a", "feedback": "in suede"}',
                    "a suede boot",  # the rewrite
                    "Here are some suede boots.",  # the reply
                ],
                name="fake",
            )
        },
        default="agent",
    )
    tools.attach_rewriter(router, role="agent")
    # ``V1-full``: S2 is not in the shipped menu (D43), but the billing rule
    # it is tested for here governs every architecture that does offer it.
    agent = V1Agent(tools, router, top_k=2, tool_names=ALL_TOOLS)

    session = SessionState(session_id="t")
    session.record_results([SearchHit(item_id="a", score=1.0, rank=1)])
    [e async for e in agent.respond(session, Utterance(text="that one but in suede"))]

    purposes = [c.purpose for c in router.calls]
    assert "s2_rewrite" in purposes, "S2's call vanished from the architecture's rollup"
    assert purposes.count("s2_rewrite") == 1
    assert router.call_count == 3, "tool choice + rewrite + reply"


def test_menu_order_defaults_to_canonical_and_ignores_the_order_passed() -> None:
    """Shipped behaviour, unchanged: the live builder re-sorts.

    This is the thing arm B of the tool-choice probe exists to defeat, and it
    is why D49's ordering effect could not be reproduced in a session at all
    until the ordering became selectable.
    """
    from shoesearch.agents.toolmenu import menu_text

    shuffled = ("search_rewritten", "search_text", "search_relevance")
    assert menu_text(shuffled) == menu_text(sorted(shuffled))


def test_an_explicit_order_is_respected() -> None:
    from shoesearch.agents.toolmenu import RELEVANCE_FIRST, menu_text

    offered = ("search_text", "search_relevance", "search_rewritten")
    lines = menu_text(offered, RELEVANCE_FIRST).strip().splitlines()
    positions = {
        name: i
        for i, line in enumerate(lines)
        for name in offered
        if line.strip().startswith(name)
    }
    assert positions["search_relevance"] < positions["search_rewritten"]


def test_reordering_never_drops_or_adds_a_tool() -> None:
    """D42: a reordering must not become a tool-set difference.

    An ordering that omits an offered tool would otherwise silently shrink the
    menu, and the comparison would stop being about presentation.
    """
    from shoesearch.agents.toolmenu import ALL_TOOLS, menu_text

    partial_order = ("search_relevance",)
    reordered = menu_text(ALL_TOOLS, partial_order)
    canonical = menu_text(ALL_TOOLS)
    assert sorted(reordered.split("\n")) == sorted(canonical.split("\n"))


def test_an_unknown_tool_in_the_order_is_rejected() -> None:
    from shoesearch.agents.toolmenu import menu_text

    with pytest.raises(ValueError, match="unknown tools in order"):
        menu_text(["search_text"], ["search_telepathically"])
