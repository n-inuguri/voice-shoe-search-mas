"""V1: a single agent with tools.

One model decides what to do, calls a retrieval tool, and writes the reply.
It is the baseline any multi-agent design has to beat.

Plain Python, no orchestration framework: D13 proposes LangGraph for V1 to V4
but is unconfirmed until the M2 spike, so M1 proves the interface without it.
Every model call goes through the router, so the call and token counts are
already attributable.

Tool-call parsing is forgiving on purpose. Small local models wrap JSON in
prose and in code fences, and a parser that only accepts clean JSON would
measure the parser rather than the model. Malformed output falls back to
treating the whole utterance as a text query, and the fallback is counted.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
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
from shoesearch.llm.router import ModelRouter

TOOL_PROMPT = """You help a shopper find shoes. Choose one tool for this turn.

Tools:
{tools}

Conversation so far:
{history}

Items currently shown: {shown}
Shopper just said: {utterance}

Reply with only JSON, like {{"tool": "search_text", "query": "black leather boots"}}
"""

REPLY_PROMPT = """You are talking to a shopper. They just said: "{utterance}"

You found {count} shoes. Here are the first few:
{summary}

Reply in one short sentence, spoken aloud, talking to the shopper as "you".
Describe only what is listed above. Do not invent brands, materials or counts,
do not read out item codes, and do not talk about "the shopper".
"""


@dataclass(frozen=True)
class ToolCall:
    tool: str
    arguments: dict[str, Any]
    malformed: bool = False


def parse_tool_call(text: str) -> ToolCall | None:
    """Pull a tool call out of whatever the model produced.

    Handles fenced code blocks, leading prose and trailing commentary. Returns
    None when nothing JSON-shaped is present at all.
    """
    candidate = _strip_fences(text)
    for blob in _json_candidates(candidate):
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        tool = parsed.get("tool") or parsed.get("name")
        if not isinstance(tool, str):
            continue
        arguments = parsed.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {k: v for k, v in parsed.items() if k not in {"tool", "name"}}
        return ToolCall(tool=tool, arguments=arguments)
    return None


def _strip_fences(text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    return fenced.group(1) if fenced else text


def _json_candidates(text: str) -> list[str]:
    """Every balanced ``{...}`` span, longest first."""
    spans: list[str] = []
    starts: list[int] = []
    for i, char in enumerate(text):
        if char == "{":
            starts.append(i)
        elif char == "}" and starts:
            spans.append(text[starts.pop() : i + 1])
    return sorted(spans, key=len, reverse=True)


class TurnState(TypedDict, total=False):
    """What flows between the graph's nodes.

    The session itself rides along rather than being closed over, so a node
    is a function of its input: that is what makes the fan-out variants
    (V2 to V4) able to run nodes concurrently without sharing mutable state
    by accident.
    """

    session: SessionState
    utterance: str
    call: ToolCall
    result: Any
    reply: str


class V1Agent:
    """Single agent: one tool-choice call, one reply call, per turn.

    Orchestrated with LangGraph (D13), confirmed by the M2 spike at +0.80 ms
    per turn -- 0.010% of the budget. For a linear turn the graph buys
    nothing on its own; it is here so V1 is built the same way as the
    multi-agent variants it is the baseline for, and so the comparison
    between them measures the architecture rather than the plumbing.

    The router stays the chokepoint. Nodes call it directly, which is what
    the spike checked: no model call is hidden inside the framework, so call
    and token counts remain attributable.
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
        #: Which tools this agent is offered. The default is the two search
        #: tools (D43): offered all four in the re-validation, V1 picked
        #: ``search_composed`` on 4 of 427 turns and scored worse than this.
        #: ``V1-full`` is the four-tool agent the comparison needs -- parity
        #: belongs to the experiment (D42), not to what ships.
        #: Menu ordering for this run. ``None`` is the shipped canonical
        #: order; a run selects another to test D49's presentation effect.
        self.menu_order: Sequence[str] | None = menu_order

        self.tool_names = tuple(DEFAULT_TOOLS if tool_names is None else tool_names)
        self.name = variant_name("V1", self.tool_names)
        self.fallbacks = 0
        self._graph: Any | None = None

    @property
    def graph(self) -> Any:
        """Compiled once per agent: compilation is ~1 ms and not per turn."""
        if self._graph is None:
            from langgraph.graph import END, START, StateGraph

            builder = StateGraph(TurnState)
            builder.add_node("choose_tool", self._choose_tool)
            builder.add_node("run_tool", self._run_tool_node)
            builder.add_node("compose_reply", self._compose_reply)
            builder.add_edge(START, "choose_tool")
            builder.add_edge("choose_tool", "run_tool")
            builder.add_edge("run_tool", "compose_reply")
            builder.add_edge("compose_reply", END)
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

    def _choose_tool(self, state: TurnState) -> TurnState:
        session = state["session"]
        decision = self.router.complete(
            TOOL_PROMPT.format(
                tools=menu_text(self.tool_names, self.menu_order),
                history=self._history(session),
                shown=", ".join(session.shown[-self.top_k :]) or "none",
                utterance=state["utterance"],
            ),
            purpose="v1_tool_choice",
        )
        call = parse_tool_call(decision.text)
        if call is None:
            self.fallbacks += 1
            call = ToolCall("search_text", {"query": state["utterance"]}, malformed=True)
        return {"call": call}

    def _run_tool_node(self, state: TurnState) -> TurnState:
        session = state["session"]
        try:
            result = self._run_tool(state["call"], session, state["utterance"])
        except (KeyError, ValueError):
            # A hallucinated item id is a tool-call error, not a crash. It is
            # one of the failure modes V1 is in the study to exhibit.
            self.fallbacks += 1
            result = self.tools.search_text(state["utterance"], top_k=self.top_k)
        session.record_results(result.hits)
        return {"result": result}

    def _compose_reply(self, state: TurnState) -> TurnState:
        result = state["result"]
        reply = self.router.complete(
            REPLY_PROMPT.format(
                utterance=state["utterance"],
                count=len(result),
                summary=self._summarise(result.hits),
            ),
            purpose="v1_reply",
        )
        return {"reply": reply.text.strip()}

    async def respond(self, session: SessionState, utterance: Utterance) -> AsyncIterator[Event]:
        session.record_turn(utterance)

        # ``ainvoke`` with synchronous nodes: LangGraph runs them in a thread,
        # which keeps the blocking model call off the event loop. Safe here
        # because the graph is linear -- the tracer's single parent stack
        # cannot survive genuine fan-out, which is D20 and lands before V2.
        final: TurnState = await self.graph.ainvoke(
            {"session": session, "utterance": utterance.text}
        )
        result = final["result"]

        # V1 speaks and shows together at the end: it has nothing to say until
        # the reasoning is done. V2 exists to break exactly this coupling.
        yield Speak(final.get("reply") or "Here is what I found.")
        yield ShowResults(hits=result.hits, strategy=f"v1_{final['call'].tool}")

        if session.turn_number >= self.max_turns:
            yield Done(DoneReason.TURN_LIMIT)

    def _run_tool(self, call: ToolCall, session: SessionState, utterance: str = ""):  # noqa: ANN202
        """Shared with V2 and, in spirit, V3: tool parity is a fairness
        requirement, so the menu and the runner live in one place (D42)."""
        if call.tool not in self.tool_names:
            raise ValueError(f"tool {call.tool!r} was not offered")
        return run_tool(
            self.tools, call.tool, call.arguments, session, utterance, top_k=self.top_k
        )

    def _summarise(self, hits: list, limit: int = 5) -> str:
        """What was found, in words the model can actually repeat.

        This used to pass item ids -- "8051306-72, 8013753-3" -- which told
        the model nothing. With a fake LLM that ignored its prompt it looked
        fine; with a real one it produced a confident falsehood, telling a
        shopper "no specific leather shoes were listed" while the grid beside
        it showed three leather shoes. A model cannot describe what it was
        never shown, and "false attribute claims" is a metric this project
        reports, so the fix belongs here rather than in the prompt.
        """
        if not hits:
            return "- nothing"
        chosen = hits[:limit]
        try:
            details = self.tools.get_item_details([hit.item_id for hit in chosen])
        except Exception:  # noqa: BLE001 - a reply without detail beats no reply
            details = {}
        lines = []
        for hit in chosen:
            row = details.get(hit.item_id, {})
            facts = [
                str(row[key])
                for key in ("brand", "material", "sub_category", "closure", "gender")
                if row.get(key)
            ]
            lines.append(f"- {', '.join(facts)}" if facts else f"- {hit.item_id}")
        return "\n".join(lines)

    def _history(self, session: SessionState) -> str:
        if not session.turns[:-1]:
            return "(nothing yet)"
        return "\n".join(f"shopper: {turn.text}" for turn in session.turns[:-1][-4:])
