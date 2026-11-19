"""Does the tracer still attribute parents correctly when branches run at once?

Run: ``uv run --extra experiments python experiments/tracing_under_fanout.py``

Part 1 traced a linear graph and passed, but that is the easy case. D13 covers
V1 to V4, and V3 is a specialist team: an orchestrator fanning out to intent,
preference, retrieval and critic agents. Fan-out is where this breaks, if it
breaks, for two reasons:

* ``Tracer`` keeps an **explicit parent stack** and is documented as not
  thread-safe (D19). Two nodes running at once push and pop that one stack.
* LangGraph may run a *sync* node function in a thread pool. A span opened on
  a worker thread would nest under whatever that thread last saw.

Both would corrupt parent links silently: the spans still appear, the tree is
just wrong, and every latency attribution built on it (H3, H6, and the
framework-overhead subtraction itself) would be quietly false.

This checks three things under fan-out:

1. **Thread identity.** Which thread does each node body actually run on?
2. **Parentage.** Is every node's span still a child of the turn span?
3. **Interleaving.** Did two branches overlap in wall-clock time, and did the
   stack survive it?

A pass here means D13 extends to V2 to V4. A fail does not sink LangGraph: it
means the tracer needs a per-branch child tracer, and that cost belongs in the
decision.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shoesearch.tracing import SpanKind, Tracer  # noqa: E402

MAIN_THREAD = threading.get_ident()
#: Long enough that two branches genuinely overlap if they run concurrently.
NODE_WORK_S = 0.05


def merge(left: list, right: list) -> list:
    """Reducer so parallel branches can all append to one list."""
    return left + right


class FanState(TypedDict, total=False):
    utterance: str
    observations: Annotated[list, merge]


def _observation(name: str, span, thread: int, started: float) -> dict:
    return {
        "observations": [
            {
                "agent": name,
                "thread": thread,
                "on_main_thread": thread == MAIN_THREAD,
                "span_id": span.span_id,
                "parent_id": span.parent_id,
                "start": started,
                "end": time.perf_counter(),
            }
        ]
    }


#: Set to the live turn span before each graph run, so a branch can seed its
#: own tracer from it. In V3 proper this is passed through the graph state.
TURN_SPAN: dict[str, Any] = {}


def specialist(name: str, tracer: Tracer, sync: bool, branched: bool):
    """One specialist agent, as V3 will have: it opens a span and works.

    The two paths must wait in the way their own world waits. A sync node
    blocks the thread it is given; an async node *awaits*, as it will when it
    is really waiting on Ollama over HTTP. Using ``time.sleep`` inside the
    async node would block the event loop and make LangGraph look serial when
    it is not -- an artifact of the probe, not a property of the framework.
    """

    def tracer_for() -> Tracer:
        return BranchTracer(tracer, TURN_SPAN["span"]) if branched else tracer

    def sync_node(state: FanState) -> dict:
        thread = threading.get_ident()
        local = tracer_for()
        with local.span(f"agent.{name}", SpanKind.AGENT, **{"agent.name": name}) as span:
            started = time.perf_counter()
            time.sleep(NODE_WORK_S)
            span.set(**{"agent.thread": thread})
        return _observation(name, span, thread, started)

    async def async_node(state: FanState) -> dict:
        thread = threading.get_ident()
        local = tracer_for()
        with local.span(f"agent.{name}", SpanKind.AGENT, **{"agent.name": name}) as span:
            started = time.perf_counter()
            await asyncio.sleep(NODE_WORK_S)
            span.set(**{"agent.thread": thread})
        return _observation(name, span, thread, started)

    return sync_node if sync else async_node


class BranchTracer(Tracer):
    """The proposed remedy: one tracer *view* per concurrent branch.

    Shares the parent's span list and trace id, so the whole trace still comes
    out of one place, but carries **its own parent stack** seeded at the span
    the branch hangs off. Concurrent branches therefore never touch each
    other's stack, while nesting *inside* a branch keeps working normally.

    This keeps the property D19 bought -- parents are explicit, never inferred
    from ambient context -- and adds the one D19 did not anticipate, because
    M1 had nothing that ran two things at once.
    """

    def __init__(self, parent: Tracer, parent_span) -> None:  # noqa: ANN001
        self.trace_id = parent.trace_id
        self.spans = parent.spans  # shared: one trace, many writers
        self._stack = [parent_span]  # private: this branch only
        self._clock = parent._clock  # noqa: SLF001 - same clock or the maths lies


def build_fan(tracer: Tracer, sync: bool, branched: bool = False):  # noqa: ANN201
    """orchestrator -> {intent, preference, retrieval, critic} -> merge."""
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(FanState)
    builder.add_node("orchestrator", lambda s: {"observations": []})
    for name in ("intent", "preference", "retrieval", "critic"):
        builder.add_node(name, specialist(name, tracer, sync, branched))
        builder.add_edge("orchestrator", name)
        builder.add_edge(name, "merge")
    builder.add_node("merge", lambda s: {"observations": []})
    builder.add_edge(START, "orchestrator")
    builder.add_edge("merge", END)
    return builder.compile()


async def run_case(sync: bool, branched: bool = False) -> dict[str, Any]:
    tracer = Tracer()
    graph = build_fan(tracer, sync, branched)

    with (
        tracer.span("session", SpanKind.SESSION),
        tracer.span("turn", SpanKind.TURN, **{"turn.number": 1}) as turn_span,
    ):
        TURN_SPAN["span"] = turn_span
        started = time.perf_counter()
        final = await graph.ainvoke({"utterance": "find me boots"})
        wall = time.perf_counter() - started

    observations = final["observations"]
    agent_spans = tracer.of_kind(SpanKind.AGENT)

    # 2. Parentage: every agent span must hang off the turn span.
    correct_parent = sum(1 for s in agent_spans if s.parent_id == turn_span.span_id)

    # 3. Interleaving: did any two branches overlap in wall-clock time?
    overlaps = 0
    for i, a in enumerate(observations):
        for b in observations[i + 1 :]:
            if a["start"] < b["end"] and b["start"] < a["end"]:
                overlaps += 1

    return {
        "mode": ("sync nodes" if sync else "async nodes")
        + (", branch tracer (proposed fix)" if branched else ", shared tracer (M1 as built)"),
        "agents": len(agent_spans),
        "correct_parent": correct_parent,
        "off_main_thread": sum(1 for o in observations if not o["on_main_thread"]),
        "distinct_threads": len({o["thread"] for o in observations}),
        "overlaps": overlaps,
        "wall_s": wall,
        "serial_s": len(observations) * NODE_WORK_S,
        "stack_empty_after": len(tracer._stack) == 0,  # noqa: SLF001 - the point
        "errors": sum(1 for s in tracer.spans if s.status == "error"),
    }


def report(r: dict[str, Any]) -> bool:
    ok = r["correct_parent"] == r["agents"] and r["stack_empty_after"] and r["errors"] == 0
    print(f"\n  {r['mode']}")
    print(f"    agent spans              : {r['agents']}")
    print(f"    correctly parented       : {r['correct_parent']}/{r['agents']}")
    print(f"    ran off the main thread  : {r['off_main_thread']}/{r['agents']}")
    print(f"    distinct threads used    : {r['distinct_threads']}")
    print(f"    overlapping branch pairs : {r['overlaps']}")
    print(
        f"    wall {r['wall_s'] * 1000:.0f} ms vs {r['serial_s'] * 1000:.0f} ms if serial"
        f"  -> {'CONCURRENT' if r['wall_s'] < r['serial_s'] * 0.8 else 'SERIAL'}"
    )
    print(f"    parent stack empty after : {r['stack_empty_after']}")
    print(f"    -> {'PASS' if ok else 'FAIL'}")
    return ok


async def main() -> int:
    print("D13 spike part 2: tracing a parallel (V3-shaped) graph")
    print("=" * 62)
    print(f"  main thread: {MAIN_THREAD}, four specialists fanning out from one orchestrator")

    print("\n--- as M1 built it: one tracer, one shared parent stack ---")
    as_built = [await run_case(sync=True), await run_case(sync=False)]
    built_ok = [report(r) for r in as_built]

    print("\n--- with the proposed fix: one tracer view per branch ---")
    fixed = [await run_case(sync=True, branched=True), await run_case(sync=False, branched=True)]
    fixed_ok = [report(r) for r in fixed]

    print("\n" + "=" * 62)
    concurrent = any(r["overlaps"] for r in as_built)
    print(f"LangGraph really does run the fan-out concurrently: {concurrent}")
    print(f"M1 tracer as built, under fan-out : {'PASS' if all(built_ok) else 'FAIL'}")
    print(f"With per-branch tracer views      : {'PASS' if all(fixed_ok) else 'FAIL'}")

    if all(fixed_ok) and not all(built_ok):
        print("\nVERDICT: LangGraph is sound; the M1 *tracer* is what cannot")
        print("         survive fan-out. A per-branch tracer view fixes it and")
        print("         keeps parents explicit (D19). Confirm D13, and land the")
        print("         tracer change before V2, not before V1.")
        return 0
    if all(built_ok):
        print("\nVERDICT: no change needed; the stack survives fan-out as built.")
        return 0
    print("\nVERDICT: the proposed fix does not hold. Do not build V2 to V4 on this.")
    return 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
