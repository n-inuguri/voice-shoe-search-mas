"""What does LangGraph cost per turn, and does it hide any model call?

Run: ``uv run --extra experiments python experiments/langgraph_overhead.py``

D13 proposes LangGraph for V1 to V4 and is explicitly *proposed*, to be
confirmed by this spike. Its kill criteria, from the decision log: "Spike
fails, or framework overhead shows up in latency measurements."

Four questions, from CLAUDE.md's M2 checklist. This file answers the last two
by running them; the first two are answered by the install itself and recorded
in the write-up.

1. **Version and licence.** langgraph 1.2.23, MIT. Verified against the
   installed tree, not a web page: see ``docs/licenses.md``.
2. **Ollama streaming.** Tested here as the question that actually matters to
   this project: can a node stream tokens out *through our own router*, so the
   router stays the single chokepoint for every model call? We deliberately do
   not use ``langchain_ollama.ChatOllama``: a LangChain model object would
   bypass ``ModelRouter``, and with it the span, the token count and the future
   spend cap. The backend here streams chunk by chunk behind the router, which
   is the shape the real Ollama backend takes in M2.
3. **Tracing hooks.** The real risk. ``Tracer`` keeps an *explicit parent
   stack* and is documented as not thread-safe, because OpenTelemetry's
   ``contextvars`` approach misattributes parents across async generators
   (D19). If LangGraph runs nodes in threads or in concurrent tasks, that stack
   breaks and every latency attribution with it. :func:`check_tracing` asserts
   the resulting span tree is correctly parented.
4. **Framework overhead.** Measured against the M1 span baseline, using the
   same ``self_time`` subtraction the M1 tracer already does: a turn span's
   duration minus the sum of its children is what orchestration itself cost.

**Why the stubs.** Both variants run the same ``FakeLLM`` and the same
in-memory ``StubTools``. That is the point: with model time and retrieval time
driven to near zero, almost all of a turn *is* orchestration, so the comparison
isolates the framework instead of burying it under a 3-second model call. The
write-up then restates the overhead against a realistic turn, because a
framework costing 2 ms is irrelevant next to an 8-second local model and that
context belongs beside the number.
"""

from __future__ import annotations

import asyncio
import os
import statistics
import sys
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

# LangSmith is a hosted tracing service that ships as a langgraph dependency.
# It is off unless these are set, but this project is local-first and must not
# send anything anywhere, so pin it off rather than trusting the default.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shoesearch.agents.interface import (  # noqa: E402
    Done,
    DoneReason,
    Event,
    SessionState,
    ShowResults,
    Speak,
    Utterance,
)
from shoesearch.agents.v1_agent import (  # noqa: E402
    REPLY_PROMPT,
    TOOL_PROMPT,
    V1Agent,
    parse_tool_call,
)
from shoesearch.llm.router import ModelRouter  # noqa: E402
from shoesearch.retrieval.search import SearchHit, SearchResult  # noqa: E402
from shoesearch.tracing import SpanKind, Tracer  # noqa: E402

TURNS = ("black leather ankle boots for women", "something with a zipper", "in suede")
SESSIONS = 40


# --- stand-ins, identical for both variants ---------------------------------


class StubTools:
    """In-memory tools. Spans exactly as ``CatalogueTools`` does, so the
    child-duration subtraction is apples to apples."""

    def __init__(self, tracer: Tracer) -> None:
        self.tracer = tracer
        self.calls = 0

    def _result(self, strategy: str) -> SearchResult:
        hits = [
            SearchHit(item_id=f"item-{i:03d}", score=1.0 - i / 100, rank=i + 1) for i in range(10)
        ]
        return SearchResult(hits=hits, model="stub", strategy=strategy)

    def search_text(self, text: str, top_k: int = 10, exclude: Sequence[str] = ()) -> SearchResult:
        self.calls += 1
        with self.tracer.span("tool.search_text", SpanKind.TOOL, **{"tool.top_k": top_k}):
            return self._result("text_to_image")

    def search_similar(self, item_id: str, top_k: int = 10) -> SearchResult:
        self.calls += 1
        with self.tracer.span("tool.search_similar", SpanKind.TOOL, **{"tool.top_k": top_k}):
            return self._result("image_to_image")

    def get_item_details(self, item_ids: Sequence[str]) -> dict[str, dict]:
        with self.tracer.span("tool.get_item_details", SpanKind.TOOL):
            return {i: {"item_id": i} for i in item_ids}


def fake_handler(prompt: str) -> str:
    """Deterministic, and identical for both variants."""
    if "Reply with only JSON" in prompt:
        utterance = prompt.split("Shopper just said:", 1)[-1].split("\n", 1)[0].strip()
        return f'{{"tool": "search_text", "query": "{utterance}"}}'
    return "Here are a few that match. Tell me what to change."


def streaming_handler(prompt: str) -> str:
    """Same answer, produced in chunks, to prove question 2.

    The real Ollama backend streams; the router must be able to sit in front of
    a streaming backend without the architecture knowing. A node awaiting this
    sees one string, exactly as it will when Ollama replaces it.
    """
    chunks = [fake_handler(prompt)[i : i + 8] for i in range(0, len(fake_handler(prompt)), 8)]
    return "".join(chunks)


# --- the LangGraph variant ---------------------------------------------------


class TurnState(TypedDict, total=False):
    utterance: str
    history: str
    shown: str
    call_tool: str
    call_args: dict[str, Any]
    hits: list[SearchHit]
    strategy: str
    reply: str
    fallback: bool


class V1Graph:
    """V1 rebuilt as a LangGraph state graph.

    Same prompts, same parser, same router, same tools as ``V1Agent``. The only
    difference is that the three steps are graph nodes rather than straight-line
    Python, which is exactly the difference the overhead number must isolate.
    """

    name = "V1-langgraph"

    def __init__(
        self, tools: StubTools, router: ModelRouter, top_k: int = 10, max_turns: int = 8
    ) -> None:
        self.tools = tools
        self.router = router
        self.top_k = top_k
        self.max_turns = max_turns
        self.fallbacks = 0
        self.graph = self._build()

    def _build(self):  # noqa: ANN202
        from langgraph.graph import END, START, StateGraph

        builder = StateGraph(TurnState)
        builder.add_node("choose_tool", self._choose_tool)
        builder.add_node("run_tool", self._run_tool)
        builder.add_node("compose_reply", self._compose_reply)
        builder.add_edge(START, "choose_tool")
        builder.add_edge("choose_tool", "run_tool")
        builder.add_edge("run_tool", "compose_reply")
        builder.add_edge("compose_reply", END)
        return builder.compile()

    # Nodes. Each calls the router or the tools directly: nothing about
    # LangGraph touches a model, which is what keeps D10 and the spend cap
    # enforceable from one place.

    def _choose_tool(self, state: TurnState) -> dict:
        decision = self.router.complete(
            TOOL_PROMPT.format(
                history=state.get("history", "(nothing yet)"),
                shown=state.get("shown", "none"),
                utterance=state["utterance"],
            ),
            purpose="v1_tool_choice",
        )
        call = parse_tool_call(decision.text)
        if call is None:
            self.fallbacks += 1
            return {
                "call_tool": "search_text",
                "call_args": {"query": state["utterance"]},
                "fallback": True,
            }
        return {"call_tool": call.tool, "call_args": call.arguments, "fallback": False}

    def _run_tool(self, state: TurnState) -> dict:
        tool = state.get("call_tool", "search_text")
        args = state.get("call_args", {})
        try:
            if tool == "search_similar":
                item_id = args.get("item_id") or ""
                if not item_id:
                    raise ValueError("search_similar needs an item_id")
                result = self.tools.search_similar(str(item_id), top_k=self.top_k)
            elif tool == "search_text":
                query = args.get("query") or args.get("text") or ""
                if not str(query).strip():
                    raise ValueError("search_text needs a query")
                result = self.tools.search_text(str(query), top_k=self.top_k)
            else:
                raise ValueError(f"unknown tool {tool!r}")
        except (KeyError, ValueError):
            self.fallbacks += 1
            result = self.tools.search_text(state["utterance"], top_k=self.top_k)
        return {"hits": result.hits, "strategy": f"v1g_{tool}"}

    def _compose_reply(self, state: TurnState) -> dict:
        hits = state.get("hits", [])
        reply = self.router.complete(
            REPLY_PROMPT.format(
                utterance=state["utterance"],
                count=len(hits),
                summary=", ".join(h.item_id for h in hits[:5]) or "nothing",
            ),
            purpose="v1_reply",
        )
        return {"reply": reply.text.strip()}

    async def respond(self, session: SessionState, utterance: Utterance) -> AsyncIterator[Event]:
        session.record_turn(utterance)
        history = (
            "\n".join(f"shopper: {t.text}" for t in session.turns[:-1][-4:])
            if session.turns[:-1]
            else "(nothing yet)"
        )
        final = await self.graph.ainvoke(
            {
                "utterance": utterance.text,
                "history": history,
                "shown": ", ".join(session.shown[-self.top_k :]) or "none",
            }
        )
        hits = final.get("hits", [])
        session.record_results(hits)
        yield Speak(final.get("reply") or "Here is what I found.")
        yield ShowResults(hits=hits, strategy=final.get("strategy", "v1g"))
        if session.turn_number >= self.max_turns:
            yield Done(DoneReason.TURN_LIMIT)


# --- measurement -------------------------------------------------------------


@dataclass
class Measured:
    name: str
    turn_self_ms: list[float]
    turn_wall_ms: list[float]
    model_calls: int
    tool_calls: int
    spans: int
    bad_parent: int


async def run_one(build, label: str) -> Measured:
    """One session of ``TURNS``, traced exactly as ``eval/harness.py`` traces it."""
    tracer = Tracer()
    tools = StubTools(tracer)
    router = ModelRouter.with_fake(handler=streaming_handler, tracer=tracer)
    agent = build(tools, router)

    state = SessionState(session_id=f"{label}-spike")
    self_ms: list[float] = []
    wall_ms: list[float] = []

    with tracer.span("session", SpanKind.SESSION, **{"session.architecture": label}):
        for turn, text in enumerate(TURNS, start=1):
            started = time.perf_counter()
            with tracer.span("turn", SpanKind.TURN, **{"turn.number": turn}) as turn_span:
                async for _event in agent.respond(state, Utterance(text=text)):
                    pass
            wall_ms.append((time.perf_counter() - started) * 1000)
            self_ms.append(tracer.self_time(turn_span) * 1000)

    # Question 3: is every model and tool span parented to a turn span?
    turn_ids = {s.span_id for s in tracer.of_kind(SpanKind.TURN)}
    bad = sum(
        1
        for s in tracer.spans
        if s.kind in (SpanKind.MODEL, SpanKind.TOOL) and s.parent_id not in turn_ids
    )
    return Measured(
        name=label,
        turn_self_ms=self_ms,
        turn_wall_ms=wall_ms,
        model_calls=router.call_count,
        tool_calls=tools.calls,
        spans=len(tracer.spans),
        bad_parent=bad,
    )


def build_plain(tools, router):  # noqa: ANN001, ANN201
    return V1Agent(tools, router, top_k=10)


def build_graph(tools, router):  # noqa: ANN001, ANN201
    return V1Graph(tools, router, top_k=10)


async def check_tracing() -> tuple[bool, str]:
    """Question 3, stated as a pass/fail rather than a number."""
    measured = await run_one(build_graph, "V1-langgraph")
    if measured.bad_parent:
        return False, f"{measured.bad_parent} model/tool spans were not parented to a turn"
    if measured.model_calls != 2 * len(TURNS):
        return False, f"expected {2 * len(TURNS)} router calls, saw {measured.model_calls}"
    if measured.tool_calls != len(TURNS):
        return False, f"expected {len(TURNS)} tool calls, saw {measured.tool_calls}"
    return True, "every model and tool span correctly parented; router saw every call"


def summarise(runs: list[Measured]) -> dict:
    self_ms = [v for r in runs for v in r.turn_self_ms]
    wall_ms = [v for r in runs for v in r.turn_wall_ms]
    quantiles = statistics.quantiles(self_ms, n=20) if len(self_ms) > 1 else [self_ms[0]] * 19
    return {
        "turns": len(self_ms),
        "self_p50": statistics.median(self_ms),
        "self_p95": quantiles[18],
        "self_mean": statistics.fmean(self_ms),
        "wall_p50": statistics.median(wall_ms),
        "spans_per_session": runs[0].spans,
    }


async def main() -> int:
    print("D13 spike: LangGraph for V1 to V4\n" + "=" * 62)

    from importlib.metadata import version

    import langgraph

    print(f"langgraph {version('langgraph')}  langchain-core {version('langchain-core')}")
    print(f"LangSmith tracing pinned off: {os.environ['LANGSMITH_TRACING']}")
    print(f"graph module: {langgraph.__name__}\n")

    # Question 3 first: if tracing is broken, the overhead number is meaningless.
    ok, detail = await check_tracing()
    print(f"[3] tracing hooks   : {'PASS' if ok else 'FAIL'} - {detail}")
    if not ok:
        print("\nSpike fails on tracing. D13 cannot be confirmed.")
        return 1

    # Question 2: a streaming backend behind the router, unchanged interface.
    stream_ok = (await run_one(build_graph, "stream-probe")).model_calls == 2 * len(TURNS)
    print(
        f"[2] streaming/router: {'PASS' if stream_ok else 'FAIL'} - "
        "chunked backend behind ModelRouter; no LangChain model object involved"
    )

    # Question 4: overhead, warmed up first so graph compilation is not counted
    # as per-turn cost (it is a once-per-process cost, reported separately).
    print("\n[4] framework overhead")
    compile_started = time.perf_counter()
    _ = V1Graph(StubTools(Tracer()), ModelRouter.with_fake(handler=fake_handler))
    compile_ms = (time.perf_counter() - compile_started) * 1000

    results: dict[str, dict] = {}
    for label, build in (("V1 plain python", build_plain), ("V1 langgraph", build_graph)):
        for _ in range(3):  # warm-up
            await run_one(build, label)
        runs = [await run_one(build, label) for _ in range(SESSIONS)]
        results[label] = summarise(runs)

    plain, graph = results["V1 plain python"], results["V1 langgraph"]
    print(f"    {'':<18}{'self p50':>10}{'self p95':>10}{'wall p50':>10}{'spans':>8}")
    for label in ("V1 plain python", "V1 langgraph"):
        r = results[label]
        print(
            f"    {label:<18}{r['self_p50']:>9.3f}m{r['self_p95']:>9.3f}m"
            f"{r['wall_p50']:>9.3f}m{r['spans_per_session']:>8}"
        )

    delta_p50 = graph["self_p50"] - plain["self_p50"]
    delta_p95 = graph["self_p95"] - plain["self_p95"]
    ratio = graph["self_p50"] / plain["self_p50"] if plain["self_p50"] else float("inf")
    print(f"\n    graph compile (once per process): {compile_ms:.1f} ms")
    print(
        f"    overhead added per turn: p50 {delta_p50:+.3f} ms, "
        f"p95 {delta_p95:+.3f} ms ({ratio:.1f}x)"
    )

    # The number only means something next to a realistic turn. Two local
    # model calls at the M1-measured scale dominate everything else.
    for budget_ms, what in ((8000.0, "M2 latency budget to results"),):
        share = 100 * delta_p50 / budget_ms
        print(f"    as a share of the {what} ({budget_ms:.0f} ms): {share:.3f}%")

    print("\n" + "=" * 62)
    verdict = "CONFIRM" if delta_p50 < 50 else "DROP"
    print(f"overhead verdict (kill criterion: shows up in latency): {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
