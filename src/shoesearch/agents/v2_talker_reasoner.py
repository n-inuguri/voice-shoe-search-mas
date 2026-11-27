"""V2: talker-reasoner.

A small fast model speaks while a larger one does the work. It exists to test
H3 -- that splitting the turn sharply cuts time to first response without
costing accuracy -- and it is the first variant that genuinely fans out, which
is why the tracer had to learn per-branch views (D20) before it could be built.

**What V1 could not do.** V1 emits ``Speak`` and ``ShowResults`` together at
the end of the turn, because it has nothing to say until the reasoning is
finished: the shopper waits ~2.7 s in silence. V2 breaks that coupling. The
talker answers from the utterance alone, in a few hundred milliseconds, and the
reasoner's results follow when they are ready.

**The failure mode this design invites, and the guard against it.** The talker
speaks *before* any shoe has been retrieved, so it knows nothing about what
will be shown. A talker that describes results is inventing them, and "false
attribute claims" is a metric this project reports. So the talker is given no
results, is told it has none, and is prompted to restate the request rather
than answer it. The architecture doc names state sync between the two halves
as V2's main risk; this is the sharp edge of it.

**On concurrency, measured.** This docstring used to say Ollama answers one
request at a time, so the reasoner was queued behind the talker and the code
was concurrent while the server was not. **That is wrong.** Ollama does serve
different models concurrently: 1.71x to 1.75x measured across two 60-session
pilots (model work over elapsed model time), consistently.

**What the pilots actually found** (D35, 60 sessions each):

* Accuracy: V2 ties V1 on **60 of 60 paired sessions** at k=1 and k=5, with
  identical result sequences in every one. That is structural, not luck -- the
  talker never touches retrieval, so this split *cannot* change what is found.
  V2 is V1 plus a second voice.
* Latency: the premise holds. V2 speaks a median **335 ms** before it shows,
  on 177 of 177 turns, measured with the scripted shopper.
* The first measurement of that gap said **1 ms** and was the apparatus: an
  11 GB-ish simulated shopper resident beside the system starves the talker.
  Accuracy therefore comes from the LLM-shopper run and latency from the
  scripted one, because each shopper makes the other number meaningless.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Sequence
from typing import Any, TypedDict

from shoesearch.agents.interface import (
    Done,
    DoneReason,
    Event,
    SessionState,
    ShowResults,
    Speak,
    Utterance,
)
from shoesearch.agents.toolmenu import DEFAULT_TOOLS, menu_text, run_tool, variant_name
from shoesearch.agents.tools import SearchTools
from shoesearch.agents.v1_agent import ToolCall, parse_tool_call
from shoesearch.llm.router import ModelRouter

TALKER_PROMPT = """You are a shop assistant talking to a shopper. They just said:
"{utterance}"

{history}
You are about to search, so you have NOT seen any shoes yet.

Say one short sentence, out loud, telling them what you are going looking for.

Rules:
- you have no results, so do not mention any shoe, brand, material or number
- do not say what you found, because you have not found anything yet
- one sentence, spoken, addressed to them as "you"
- say it once; do not restate it afterwards in their words
"""

REASONER_PROMPT = """You help a shopper find shoes. Choose one tool for this turn.

Tools:
{tools}

Conversation so far:
{history}

Items currently shown: {shown}
Shopper just said: {utterance}

Reply with only JSON, like {{"tool": "search_text", "query": "black leather boots"}}
"""


class TurnState(TypedDict, total=False):
    """What flows between the graph's nodes.

    ``talk`` writes ``reply``; ``reason`` writes ``call`` and ``result``. The
    two sets must stay disjoint: a key written by both concurrent nodes is one
    channel receiving two values in a superstep, which LangGraph rejects.
    """

    session: SessionState
    utterance: str
    talk_router: ModelRouter
    reason_router: ModelRouter
    reply: str
    call: ToolCall
    result: Any


class V2TalkerReasoner:
    """Two models per turn: one to speak, one to search.

    The split is the point of comparison. V1 spends two calls on one model and
    says nothing until both are done; V2 spends one call on a small model that
    speaks immediately and one on the large model that searches. So V2 should
    be both **faster to first response** and **cheaper in tokens** than V1,
    while retrieving through the identical tools -- which is what makes any
    difference in success@k attributable to the architecture.
    """


    def __init__(
        self,
        tools: SearchTools,
        router: ModelRouter,
        top_k: int = 10,
        max_turns: int = 8,
        tool_names: Sequence[str] | None = None,
        menu_order: Sequence[str] | None = None,
    ) -> None:
        self.tools = tools
        self.router = router
        self.top_k = top_k
        self.max_turns = max_turns
        #: Same default as V1, and for the same reason (D43). Keeping V2's
        #: menu equal to V1's is what makes the latency gap between them
        #: readable: differ the toolbox and the comparison measures that.
        #: Menu ordering for this run. ``None`` is the shipped canonical
        #: order; a run selects another to test D49's presentation effect.
        self.menu_order: Sequence[str] | None = menu_order

        self.tool_names = tuple(DEFAULT_TOOLS if tool_names is None else tool_names)
        self.name = variant_name("V2", self.tool_names)
        self.fallbacks = 0
        self._graph: Any | None = None

    @property
    def graph(self) -> Any:
        """Compiled once: the two halves as concurrent branches of one graph.

        Both nodes take an edge from START, so LangGraph runs them in one
        superstep. Two things about this were settled by measurement rather
        than by reading, in ``experiments/langgraph_parallel_emission.py``:

        ``astream(stream_mode="updates")`` emits **per node as it finishes**,
        not per superstep -- the fast node's update arrives at +209 ms while
        the slow one is still running. That is what lets ``respond`` speak
        before the search is done, and without it V2 would be V1 with extra
        steps.

        The state must be a ``TypedDict`` whose keys the two nodes do not
        share. ``StateGraph(dict)`` makes the whole state one ``LastValue``
        channel and concurrent writes raise ``InvalidUpdateError``; separate
        keys are separate channels. So ``talk`` writes only ``reply`` and
        ``reason`` writes only ``call`` and ``result``, and the disjointness
        is load-bearing rather than tidiness.
        """
        if self._graph is None:
            from langgraph.graph import END, START, StateGraph

            builder = StateGraph(TurnState)
            builder.add_node("talk", self._talk_node)
            builder.add_node("reason", self._reason_node)
            builder.add_edge(START, "talk")
            builder.add_edge(START, "reason")
            builder.add_edge("talk", END)
            builder.add_edge("reason", END)
            self._graph = builder.compile()
        return self._graph

    def warm(self) -> float:
        """Build the graph before any shopper is waiting. Returns seconds.

        The ``langgraph`` import inside ``graph`` is lazy, and the first one
        costs about 700 ms -- which landed inside the first turn and was
        reported as that turn's latency. Identical in shape to the CLIP
        encoder cold start, and fixed the same way: pay it at startup, where
        it is visible as startup rather than as a slow system. Anything
        serving turns calls this, exactly as it calls ``tools.warm()``.
        """
        started = time.perf_counter()
        _ = self.graph
        return time.perf_counter() - started

    # --- the two halves ---------------------------------------------------

    def _history(self, session: SessionState) -> str:
        earlier = session.turns[:-1][-4:]
        if not earlier:
            return ""
        return "Earlier they said:\n" + "\n".join(f"- {turn.text}" for turn in earlier) + "\n"

    def talk(self, session: SessionState, utterance: str, router: ModelRouter) -> str:
        """The fast half. Knows the request and nothing else, deliberately."""
        response = router.complete(
            TALKER_PROMPT.format(utterance=utterance, history=self._history(session)),
            role="talker",
            purpose="v2_talk",
        )
        spoken = " ".join(response.text.split()).strip().strip('"')
        if not spoken:
            self.fallbacks += 1
            return "Let me find those for you."
        return spoken

    def reason(self, session: SessionState, utterance: str, router: ModelRouter):  # noqa: ANN201
        """The slow half: choose a tool, run it, record what was shown."""
        decision = router.complete(
            REASONER_PROMPT.format(
                tools=menu_text(self.tool_names, self.menu_order),
                history="\n".join(f"shopper: {t.text}" for t in session.turns[:-1][-4:])
                or "(nothing yet)",
                shown=", ".join(session.shown[-self.top_k :]) or "none",
                utterance=utterance,
            ),
            role="reasoner",
            purpose="v2_tool_choice",
        )
        call = parse_tool_call(decision.text)
        if call is None:
            self.fallbacks += 1
            call = ToolCall("search_text", {"query": utterance}, malformed=True)

        try:
            result = self._run_tool(call, session, utterance)
        except (KeyError, ValueError):
            self.fallbacks += 1
            call = ToolCall("search_text", {"query": utterance}, malformed=True)
            result = self.tools.search_text(utterance, top_k=self.top_k)
        return call, result

    def _run_tool(self, call: ToolCall, session: SessionState, utterance: str = ""):  # noqa: ANN202
        """The same menu and runner V1 uses: tool parity is what keeps a
        V1-versus-V2 gap about the architecture rather than the toolbox (D42)."""
        if call.tool not in self.tool_names:
            raise ValueError(f"tool {call.tool!r} was not offered")
        return run_tool(
            self.tools, call.tool, call.arguments, session, utterance, top_k=self.top_k
        )

    # --- graph nodes, which only adapt the halves to LangGraph's dict state -

    def _talk_node(self, state: dict) -> dict:
        return {"reply": self.talk(state["session"], state["utterance"], state["talk_router"])}

    def _reason_node(self, state: dict) -> dict:
        call, result = self.reason(state["session"], state["utterance"], state["reason_router"])
        return {"call": call, "result": result}

    # --- the turn ----------------------------------------------------------

    async def respond(self, session: SessionState, utterance: Utterance) -> AsyncIterator[Event]:
        session.record_turn(utterance)

        # Each branch gets its own router, so its spans are parented to the
        # turn rather than to whichever branch happened to be on the stack
        # (D20). The call list is shared, so the turn's token count is still
        # the whole turn's.
        parent = self.router.tracer.current
        talk_router = self.router.branch(parent)
        reason_router = self.router.branch(parent)

        # Streamed per node rather than awaited as a whole: that is the only
        # reason the shopper hears anything before the search finishes. Each
        # update is emitted as its node returns, so `talk` lands first and
        # `reason` follows whenever it is ready.
        spoken = False
        result = None
        call: ToolCall | None = None
        async for update in self.graph.astream(
            TurnState(
                session=session,
                utterance=utterance.text,
                talk_router=talk_router,
                reason_router=reason_router,
            ),
            stream_mode="updates",
        ):
            if "talk" in update:
                spoken = True
                yield Speak(update["talk"].get("reply") or "Let me find those for you.")
            if "reason" in update:
                call = update["reason"]["call"]
                result = update["reason"]["result"]

        # A talker that failed must not cost the turn its results: the whole
        # design premise is that the two halves are independent.
        if not spoken:
            self.fallbacks += 1
            yield Speak("Let me find those for you.")

        if result is not None and call is not None:
            session.record_results(result.hits)
            yield ShowResults(hits=result.hits, strategy=f"v2_{call.tool}")

        if session.turn_number >= self.max_turns:
            yield Done(DoneReason.TURN_LIMIT)
