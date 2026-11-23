"""Can a LangGraph fan-out emit from one branch before the other finishes?

V2 (talker-reasoner) rests entirely on the answer. Its premise is that a small
model speaks while a large one searches, so the shopper hears something after a
few hundred milliseconds instead of waiting ~2.7 s. If LangGraph only surfaces
state once a whole superstep completes -- which is what a bulk-synchronous
execution model would do, and what its documentation's "superstep" vocabulary
suggests -- then the fast branch's reply is held until the slow branch returns
and V2 is V1 with extra steps.

Kill criterion, stated before running: **the fast branch's update must arrive
while the slow branch is still running.** If the two arrive together, V2 cannot
be built as a fan-out and the design has to change -- either a sequential graph
whose first node is the talker, or orchestration outside the framework, which
would be a divergence from D13 worth recording.

Secondary question, found the hard way: what state schema survives two nodes
writing at once?

Run:

    uv run python experiments/langgraph_parallel_emission.py
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, TypedDict

FAST_S = 0.2
SLOW_S = 1.0
#: The fast update must land at least this far before the slow one for the
#: split to be worth the second model.
MARGIN_S = 0.5


class TurnState(TypedDict, total=False):
    """Disjoint keys: ``talk`` writes ``reply``, ``reason`` writes ``result``."""

    utterance: str
    reply: str
    result: Any


def _fast(state: dict) -> dict:
    time.sleep(FAST_S)
    return {"reply": "spoken"}


def _slow(state: dict) -> dict:
    time.sleep(SLOW_S)
    return {"result": "shoes"}


def _build(schema: Any, parallel: bool) -> Any:  # noqa: ANN401
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(schema)
    builder.add_node("talk", _fast)
    builder.add_node("reason", _slow)
    if parallel:
        builder.add_edge(START, "talk")
        builder.add_edge(START, "reason")
        builder.add_edge("talk", END)
        builder.add_edge("reason", END)
    else:
        builder.add_edge(START, "talk")
        builder.add_edge("talk", "reason")
        builder.add_edge("reason", END)
    return builder.compile()


async def _timed(graph: Any) -> list[tuple[str, float]]:  # noqa: ANN401
    started = time.perf_counter()
    seen: list[tuple[str, float]] = []
    async for update in graph.astream({"utterance": "hi"}, stream_mode="updates"):
        for node in update:
            seen.append((node, time.perf_counter() - started))
    return seen


async def main() -> int:
    print(f"fast node {FAST_S * 1000:.0f} ms, slow node {SLOW_S * 1000:.0f} ms\n")

    print("1. Does a plain dict state survive concurrent writes?")
    try:
        await _timed(_build(dict, parallel=True))
        print("   yes\n")
    except Exception as exc:  # noqa: BLE001 - the answer is the exception
        print(f"   **no**: {type(exc).__name__}: {str(exc).splitlines()[0]}")
        print("   -> StateGraph(dict) is one LastValue channel for the whole state.")
        print("      Concurrent branches need a TypedDict with disjoint keys.\n")

    print("2. Sequential graph, for reference:")
    for node, at in await _timed(_build(TurnState, parallel=False)):
        print(f"   +{at * 1000:7.0f} ms  {node}")

    print("\n3. Parallel graph -- the question:")
    seen = await _timed(_build(TurnState, parallel=True))
    for node, at in seen:
        print(f"   +{at * 1000:7.0f} ms  {node}")

    times = dict(seen)
    gap = times["reason"] - times["talk"]
    total = max(times.values())
    print(
        f"\n   fast branch emitted {gap * 1000:.0f} ms before the slow one"
        f"; total {total * 1000:.0f} ms against {(FAST_S + SLOW_S) * 1000:.0f} ms sequential"
    )

    passed = gap >= MARGIN_S
    print(
        f"\nVERDICT: {'PASS' if passed else 'FAIL'} -- the fast branch must emit at least"
        f" {MARGIN_S * 1000:.0f} ms early, and emitted {gap * 1000:.0f} ms early."
    )
    if passed:
        print("  astream(stream_mode='updates') emits per node, not per superstep.")
        print("  V2 can be built as a fan-out that speaks before it searches.")
    else:
        print("  V2 cannot be a fan-out. Change the design, and record why.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
