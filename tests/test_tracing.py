"""Spans, the latency attribution they exist for, and the OTel export.

Latency is a headline result (H3, H6) and the framework-overhead subtraction
is what the D13 spike needs, so the arithmetic is tested rather than trusted.
A fake clock is used throughout: real timings would make the assertions flaky
and would not test anything the arithmetic does not.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from shoesearch.agents.tools import CatalogueTools
from shoesearch.llm.router import ModelRouter
from shoesearch.tracing import NullTracer, SpanKind, Tracer
from shoesearch.tracing.otel import _as_int, export_to_otel
from shoesearch.tracing.spans import APPARATUS_ATTRIBUTE, Span


class FakeClock:
    """Advances by a fixed step on every read, so durations are exact."""

    def __init__(self, step: float = 1.0) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        return value


class ScriptedClock:
    """Returns prescribed readings, so a span tree gets exact durations.

    The tracer reads the clock once when a span opens and once when it
    closes, so the readings are listed in that order. Using the real code
    path, rather than writing timestamps onto the spans afterwards, is what
    makes these tests cover the context manager too.
    """

    def __init__(self, readings: list[float]) -> None:
        self.readings = list(readings)

    def __call__(self) -> float:
        return self.readings.pop(0)


def tracer_with_clock(step: float = 1.0) -> Tracer:
    return Tracer(trace_id="a" * 32, clock=FakeClock(step))


# --- the span tree ---------------------------------------------------------


def test_spans_nest_under_whatever_is_open() -> None:
    tracer = tracer_with_clock()
    # Nested deliberately: the nesting is what is under test here, so
    # flattening these into one `with` would hide the point. (SIM117)
    with tracer.span("session", SpanKind.SESSION) as session:  # noqa: SIM117
        with tracer.span("turn", SpanKind.TURN) as turn:
            with tracer.span("llm.call", SpanKind.MODEL):
                pass
    assert session.parent_id is None
    assert turn.parent_id == session.span_id
    assert tracer.children_of(turn)[0].name == "llm.call"
    assert [s.name for s in tracer.roots()] == ["session"]


def test_siblings_share_a_parent_rather_than_chaining() -> None:
    tracer = tracer_with_clock()
    with tracer.span("turn", SpanKind.TURN) as turn:
        with tracer.span("first", SpanKind.TOOL):
            pass
        with tracer.span("second", SpanKind.TOOL):
            pass
    assert [s.name for s in tracer.children_of(turn)] == ["first", "second"]


def test_the_stack_unwinds_even_when_the_body_raises() -> None:
    tracer = tracer_with_clock()
    with pytest.raises(ValueError, match="boom"), tracer.span("turn", SpanKind.TURN):
        raise ValueError("boom")
    assert tracer.current is None  # not left dangling
    span = tracer.spans[0]
    assert span.status == "error"
    assert "boom" in (span.error or "")
    assert span.end_time is not None  # still closed


def test_an_error_is_recorded_but_not_swallowed() -> None:
    """A tracer that ate exceptions would change the behaviour it measures."""
    tracer = tracer_with_clock()
    with pytest.raises(KeyError), tracer.span("outer", SpanKind.TURN):
        raise KeyError("missing")
    assert tracer.rollup()["errors"] == 1


def test_all_spans_share_one_trace_id() -> None:
    tracer = tracer_with_clock()
    with tracer.span("a", SpanKind.TURN), tracer.span("b", SpanKind.TOOL):
        pass
    assert {s.trace_id for s in tracer.spans} == {"a" * 32}


# --- what the spans are for: attribution -----------------------------------


def test_self_time_subtracts_the_children() -> None:
    """This is the framework-overhead number."""
    # turn opens, call 1->4, tool 4->5, turn closes at 6.
    tracer = Tracer(clock=ScriptedClock([0.0, 1.0, 4.0, 4.0, 5.0, 6.0]))
    with tracer.span("turn", SpanKind.TURN) as turn:
        with tracer.span("llm.call", SpanKind.MODEL):
            pass
        with tracer.span("tool.search", SpanKind.TOOL):
            pass
    # 6s wall, 3s model, 1s tool -> 2s was the orchestration itself.
    assert tracer.self_time(turn) == pytest.approx(2.0)


def test_rollup_splits_wall_time_into_model_tool_and_overhead() -> None:
    # session opens, call 0->7, tool 7->8, session closes at 10.
    tracer = Tracer(clock=ScriptedClock([0.0, 0.0, 7.0, 7.0, 8.0, 10.0]))
    with tracer.span("session", SpanKind.SESSION):
        with tracer.span("llm.call", SpanKind.MODEL) as call:
            call.set(**{"gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 20})
        with tracer.span("tool.search", SpanKind.TOOL):
            pass

    rollup = tracer.rollup()
    assert rollup["wall_time_s"] == pytest.approx(10.0)
    assert rollup["model_time_s"] == pytest.approx(7.0)
    assert rollup["tool_time_s"] == pytest.approx(1.0)
    assert rollup["overhead_s"] == pytest.approx(2.0)
    assert rollup["model_calls"] == 1
    assert rollup["model_tokens"] == 120


def test_a_warm_up_is_startup_not_orchestration_overhead() -> None:
    """A root INTERNAL span must not be billed as overhead.

    This was a live bug: ``demo.py --trace`` warms the encoder *after* building
    the tracer, so a 5.6 s model load sat in wall time with no model or tool
    span to account for it and was printed as orchestration overhead. Warm-ups
    exist to move a load out of the turns, so counting them against the turns
    inverts the thing they were added to fix.
    """
    # warm 0->5, then a turn 5->9 containing a 3s model call.
    tracer = Tracer(clock=ScriptedClock([0.0, 5.0, 5.0, 5.0, 8.0, 9.0]))
    with tracer.span("encoder.warm", SpanKind.INTERNAL):
        pass
    with tracer.span("turn", SpanKind.TURN), tracer.span("llm.call", SpanKind.MODEL):
        pass

    rollup = tracer.rollup()
    assert rollup["startup_s"] == pytest.approx(5.0)
    assert rollup["wall_time_s"] == pytest.approx(4.0), "the turn, not the warm-up"
    assert rollup["model_time_s"] == pytest.approx(3.0)
    assert rollup["overhead_s"] == pytest.approx(1.0), "4s turn - 3s model"


def test_an_internal_span_inside_a_turn_is_still_overhead() -> None:
    """Only *root* INTERNAL spans are startup.

    Work done inside a turn is the turn's cost whatever kind it carries, so
    the rule has to be about position, not about the span kind alone.
    """
    tracer = Tracer(clock=ScriptedClock([0.0, 0.0, 2.0, 4.0]))
    with tracer.span("turn", SpanKind.TURN), tracer.span("intent.classify", SpanKind.INTERNAL):
        pass

    rollup = tracer.rollup()
    assert rollup["startup_s"] == pytest.approx(0.0)
    assert rollup["wall_time_s"] == pytest.approx(4.0)
    assert rollup["overhead_s"] == pytest.approx(4.0)


def test_the_simulated_shopper_is_not_charged_to_the_architecture() -> None:
    """Apparatus time sits inside the session but between the turns.

    This was a live bug too, and the same shape as the warm-up above: an LLM
    shopper taking a second to decide what to say next sat inside the session
    span with no model or tool span of the architecture's to account for it.
    V0, which makes no model call at all, was reported as spending 8.8 s per
    session on orchestration overhead.
    """
    # session 0->10, holding a 1s turn and an 8s shopper call between turns.
    # The shopper's own model call nests inside it, and must not be subtracted
    # a second time on its own account.
    clock = ScriptedClock([0.0, 0.0, 1.0, 1.0, 1.0, 8.5, 9.0, 10.0])
    tracer = Tracer(clock=clock)
    with tracer.span("session", SpanKind.SESSION):
        with tracer.span("turn", SpanKind.TURN):
            pass
        with (
            tracer.span("shopper.react", SpanKind.INTERNAL, **{APPARATUS_ATTRIBUTE: True}),
            tracer.span("llm.call", SpanKind.MODEL, **{APPARATUS_ATTRIBUTE: True}),
        ):
            pass

    rollup = tracer.rollup()
    assert rollup["apparatus_s"] == pytest.approx(8.0)
    assert rollup["wall_time_s"] == pytest.approx(2.0), "the session minus the shopper"
    assert rollup["model_time_s"] == pytest.approx(0.0), "the shopper's model call is not V0's"
    assert rollup["model_calls"] == 0
    assert rollup["overhead_s"] == pytest.approx(2.0)


def test_apparatus_at_the_root_is_not_counted_twice() -> None:
    """A span cannot be both startup and apparatus, or wall is subtracted twice."""
    tracer = Tracer(clock=ScriptedClock([0.0, 3.0, 3.0, 5.0]))
    with tracer.span("shopper.opening", SpanKind.INTERNAL, **{APPARATUS_ATTRIBUTE: True}):
        pass
    with tracer.span("turn", SpanKind.TURN):
        pass

    rollup = tracer.rollup()
    assert rollup["startup_s"] == pytest.approx(0.0)
    assert rollup["apparatus_s"] == pytest.approx(3.0)
    assert rollup["wall_time_s"] == pytest.approx(2.0)


def test_overhead_never_goes_negative() -> None:
    """A child can outlast its parent's recorded bounds; a negative is wrong."""
    # session opens at 0, call 0->50, session closes at 1.
    tracer = Tracer(clock=ScriptedClock([0.0, 0.0, 50.0, 1.0]))
    with tracer.span("session", SpanKind.SESSION):  # noqa: SIM117 - nesting is the subject
        with tracer.span("llm.call", SpanKind.MODEL):
            pass
    assert tracer.rollup()["overhead_s"] == 0.0


# --- the null tracer -------------------------------------------------------


def test_the_null_tracer_records_nothing_but_still_yields_a_span() -> None:
    """Untraced code must take the same path, or the two can drift apart."""
    tracer = NullTracer()
    with tracer.span("turn", SpanKind.TURN) as span:
        span.set(anything=1)
    assert tracer.spans == []
    assert tracer.rollup()["spans"] == 0


# --- the instrumented components -------------------------------------------


def test_every_model_call_emits_a_span() -> None:
    """CLAUDE.md: every model call goes through the router and emits a span."""
    tracer = tracer_with_clock()
    router = ModelRouter.with_fake(responses=["one", "two"], tracer=tracer)
    with tracer.span("turn", SpanKind.TURN):
        router.complete("hello", purpose="tool_choice")
        router.complete("again", purpose="reply")

    calls = tracer.of_kind(SpanKind.MODEL)
    assert len(calls) == router.call_count == 2
    assert [c.attributes["gen_ai.operation.name"] for c in calls] == ["tool_choice", "reply"]
    assert all("gen_ai.usage.input_tokens" in c.attributes for c in calls)
    assert all(c.parent_id is not None for c in calls)


def test_a_router_without_a_tracer_still_works() -> None:
    router = ModelRouter.with_fake(responses=["fine"])
    assert router.complete("hi").text == "fine"
    assert router.call_count == 1


def test_tool_calls_emit_spans(tmp_path) -> None:  # noqa: ANN001
    """CatalogueTools is the shared retrieval surface; every variant uses it."""

    class FakeIndex:
        def search_similar(self, item_id, top_k=10):  # noqa: ANN001, ANN201
            return _FakeResult()

    class _FakeResult:
        strategy = "image_to_image"

        def __len__(self) -> int:
            return 3

    tracer = tracer_with_clock()
    tools = CatalogueTools(FakeIndex(), None, None, tracer=tracer)  # type: ignore[arg-type]
    tools.search_similar("item-001", top_k=3)

    span = tracer.of_kind(SpanKind.TOOL)[0]
    assert span.name == "tool.search_similar"
    assert span.attributes["tool.results"] == 3
    assert span.attributes["tool.top_k"] == 3


# --- serialising -----------------------------------------------------------


def test_jsonl_round_trips_every_span(tmp_path) -> None:  # noqa: ANN001
    tracer = tracer_with_clock()
    with tracer.span("session", SpanKind.SESSION), tracer.span("turn", SpanKind.TURN):
        pass
    path = tracer.to_jsonl(tmp_path / "traces.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["name"] for r in rows] == ["session", "turn"]
    assert rows[1]["parent_id"] == rows[0]["span_id"]
    assert all("duration_s" in r for r in rows)


def test_jsonl_appends_rather_than_truncating(tmp_path) -> None:  # noqa: ANN001
    """Many sessions share one file, so a second write must not erase the first."""
    path = tmp_path / "traces.jsonl"
    for _ in range(2):
        tracer = tracer_with_clock()
        with tracer.span("session", SpanKind.SESSION):
            pass
        tracer.to_jsonl(path)
    assert len(path.read_text().splitlines()) == 2


def test_the_tree_renders_every_span() -> None:
    tracer = tracer_with_clock()
    with tracer.span("session", SpanKind.SESSION), tracer.span("turn", SpanKind.TURN):
        pass
    rendered = tracer.tree()
    assert "session" in rendered
    assert rendered.count("\n") == 1


# --- the OTel export (D19) -------------------------------------------------


class Capture(SpanExporter):
    def __init__(self) -> None:
        self.spans: list = []

    def export(self, spans):  # noqa: ANN001, ANN201
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def exported(tracer: Tracer) -> list:
    capture = Capture()
    provider = export_to_otel(tracer, capture)
    provider.shutdown()
    return capture.spans


def test_the_export_preserves_the_recorded_parents() -> None:
    """The whole point of replaying rather than recording into OTel (D19)."""
    tracer = tracer_with_clock()
    with tracer.span("session", SpanKind.SESSION):  # noqa: SIM117 - nesting is the subject
        with tracer.span("turn", SpanKind.TURN):
            with tracer.span("llm.call", SpanKind.MODEL):
                pass

    spans = exported(tracer)
    assert len(spans) == len(tracer.spans) == 3
    by_id = {s.context.span_id: s for s in spans}
    parents = {
        s.name: (by_id[s.parent.span_id].name if s.parent and s.parent.span_id in by_id else None)
        for s in spans
    }
    assert parents == {"session": None, "turn": "session", "llm.call": "turn"}


def test_the_export_keeps_one_trace_id_matching_the_recorded_one() -> None:
    tracer = tracer_with_clock()
    with tracer.span("session", SpanKind.SESSION), tracer.span("turn", SpanKind.TURN):
        pass
    spans = exported(tracer)
    trace_ids = {s.context.trace_id for s in spans}
    assert len(trace_ids) == 1
    # The hex in the JSONL is the hex Jaeger shows, so the two correlate.
    assert next(iter(trace_ids)) == int(tracer.trace_id, 16)


def test_ids_round_trip_rather_than_being_shifted() -> None:
    assert _as_int("ff", 64) == 255
    assert _as_int("0" * 32, 128) == 1  # zero is invalid in OTel, so replaced
    assert _as_int("not-hex", 64) > 0


def test_attributes_and_errors_survive_the_export() -> None:
    tracer = tracer_with_clock()
    with (
        pytest.raises(RuntimeError),
        tracer.span("llm.call", SpanKind.MODEL, **{"gen_ai.request.model": "qwen3"}),
    ):
        raise RuntimeError("backend down")

    span = exported(tracer)[0]
    assert span.attributes["gen_ai.request.model"] == "qwen3"
    assert span.attributes["shoesearch.span_kind"] == "model"
    assert span.status.status_code.name == "ERROR"


# --- fan-out (D20) ---------------------------------------------------------


def _fan_out_with(tracer: Tracer, use_branch: bool, agents: int = 4) -> tuple[Span, list[Span]]:
    """``agents`` 'specialists' under one turn span, on that many OS threads.

    A barrier rather than a sleep: every thread is inside its own span before
    any of them leaves, so the overlap is guaranteed instead of likely. A
    timing-dependent test of a timing bug is no test at all.
    """
    import concurrent.futures
    import threading

    gate = threading.Barrier(agents)

    with tracer.span("turn", SpanKind.TURN) as turn:

        def work(n: int) -> None:
            view = tracer.branch(turn) if use_branch else tracer
            with view.span(f"agent-{n}", SpanKind.AGENT):
                gate.wait(timeout=5)

        with concurrent.futures.ThreadPoolExecutor(max_workers=agents) as pool:
            list(pool.map(work, range(agents)))

    spans = [s for s in tracer.spans if s.kind is SpanKind.AGENT]
    return turn, spans


def test_one_shared_stack_cannot_survive_fan_out() -> None:
    """The bug D20 exists for, pinned so the fix cannot be quietly reverted.

    The spans all appear and only the *tree* is wrong, which is why this went
    unnoticed: nothing errors, the trace looks populated, and every latency
    attribution built on it is false.
    """
    turn, agents = _fan_out_with(Tracer(), use_branch=False)
    assert len(agents) == 4, "every span is still recorded -- only the tree is wrong"
    correctly_parented = [s for s in agents if s.parent_id == turn.span_id]
    assert len(correctly_parented) == 1, "the spike measured exactly 1 of 4"


def test_a_branch_view_parents_every_concurrent_span() -> None:
    tracer = Tracer()
    turn, agents = _fan_out_with(tracer, use_branch=True)
    assert len(agents) == 4
    assert all(s.parent_id == turn.span_id for s in agents), "4 of 4, not 1 of 4"
    assert all(s.trace_id == tracer.trace_id for s in agents), "still one trace"
    assert len(tracer.children_of(turn)) == 4


@pytest.mark.asyncio
async def test_a_branch_view_works_for_async_fan_out_too() -> None:
    """One thread, interleaved at await points: the same bug, no threads."""
    tracer = Tracer()

    with tracer.span("turn", SpanKind.TURN) as turn:

        async def work(n: int) -> None:
            view = tracer.branch(turn)
            with view.span(f"agent-{n}", SpanKind.AGENT):
                await asyncio.sleep(0.01)

        await asyncio.gather(*(work(n) for n in range(4)))

    agents = [s for s in tracer.spans if s.kind is SpanKind.AGENT]
    assert len(agents) == 4
    assert all(s.parent_id == turn.span_id for s in agents)


def test_a_branch_shares_the_span_list_so_the_rollup_sees_everything() -> None:
    """A view that collected its own spans would hide them from the rollup."""
    tracer = Tracer()
    with tracer.span("turn", SpanKind.TURN) as turn:
        view = tracer.branch(turn)
        with view.span("llm.call", SpanKind.MODEL):
            pass

    assert len(tracer.spans) == 2
    assert tracer.rollup()["model_calls"] == 1


def test_a_branch_nests_normally_inside_itself() -> None:
    """Within one branch the stack still works: a tool under its agent."""
    tracer = Tracer()
    with tracer.span("turn", SpanKind.TURN) as turn:
        view = tracer.branch(turn)
        with view.span("agent", SpanKind.AGENT) as agent, view.span("tool.search", SpanKind.TOOL):
            pass

    tool = next(s for s in tracer.spans if s.kind is SpanKind.TOOL)
    assert tool.parent_id == agent.span_id


def test_the_null_tracer_hands_back_itself_rather_than_a_view() -> None:
    """An untraced run must not start allocating tracers per branch."""
    null = NullTracer()
    assert null.branch() is null


# --- time is not a straight line under fan-out -----------------------------


def test_overlapping_model_calls_are_not_counted_twice() -> None:
    """V2's first smoke run reported 37.5 s of model time in a 24.2 s turn.

    Summing durations is only right when nothing overlaps. Two branches each
    making a 1 s call inside a 1 s turn spent one second of wall clock on
    model work, not two -- and the overhead subtraction that D13's framework
    number rests on went negative and clamped to zero, so it read 0.0 ms for
    exactly the variants it exists to measure.
    """
    # turn 0->1; two model calls both spanning 0->1, concurrently.
    tracer = Tracer(clock=ScriptedClock([0.0, 0.0, 1.0, 0.0, 1.0, 1.0]))
    with tracer.span("turn", SpanKind.TURN):
        with tracer.span("llm.a", SpanKind.MODEL):
            pass
        with tracer.span("llm.b", SpanKind.MODEL):
            pass

    rollup = tracer.rollup()
    assert rollup["model_time_s"] == pytest.approx(1.0), "elapsed, not summed"
    assert rollup["model_work_s"] == pytest.approx(2.0), "the work is still two seconds"
    assert rollup["model_concurrency"] == pytest.approx(2.0)
    assert rollup["overhead_s"] == pytest.approx(0.0)


def test_serialised_calls_report_no_concurrency() -> None:
    """The number to put beside any latency claim from a one-at-a-time backend."""
    # turn 0->2, two 1 s calls back to back.
    tracer = Tracer(clock=ScriptedClock([0.0, 0.0, 1.0, 1.0, 2.0, 2.0]))
    with tracer.span("turn", SpanKind.TURN):
        with tracer.span("llm.a", SpanKind.MODEL):
            pass
        with tracer.span("llm.b", SpanKind.MODEL):
            pass

    rollup = tracer.rollup()
    assert rollup["model_time_s"] == pytest.approx(2.0)
    assert rollup["model_work_s"] == pytest.approx(2.0)
    assert rollup["model_concurrency"] == pytest.approx(1.0), "nothing overlapped"


def test_a_model_call_overlapping_another_branches_tool_call_is_charged_once() -> None:
    """Why the two kinds are unioned together rather than added.

    Adding covered(model) to covered(tool) would charge the overlap twice and
    drive overhead negative again, which is the bug one layer along.
    """
    # turn 0->2; model 0->2 in one branch, tool 0->2 in another.
    tracer = Tracer(clock=ScriptedClock([0.0, 0.0, 2.0, 0.0, 2.0, 2.0]))
    with tracer.span("turn", SpanKind.TURN):
        with tracer.span("llm.call", SpanKind.MODEL):
            pass
        with tracer.span("tool.search", SpanKind.TOOL):
            pass

    rollup = tracer.rollup()
    assert rollup["model_time_s"] == pytest.approx(2.0)
    assert rollup["tool_time_s"] == pytest.approx(2.0)
    assert rollup["overhead_s"] == pytest.approx(0.0), "not max(0, 2 - 2 - 2) by luck"
    assert rollup["wall_time_s"] == pytest.approx(2.0)


def test_overhead_survives_a_fan_out_that_leaves_real_gaps() -> None:
    """The case the whole fix is for: overhead must still be measurable."""
    # turn 0->10. Two concurrent calls 1->4. Nothing in flight for 1+6 = 7 s.
    tracer = Tracer(clock=ScriptedClock([0.0, 1.0, 4.0, 1.0, 4.0, 10.0]))
    with tracer.span("turn", SpanKind.TURN):
        with tracer.span("llm.a", SpanKind.MODEL):
            pass
        with tracer.span("llm.b", SpanKind.MODEL):
            pass

    rollup = tracer.rollup()
    assert rollup["model_time_s"] == pytest.approx(3.0)
    assert rollup["model_work_s"] == pytest.approx(6.0)
    assert rollup["overhead_s"] == pytest.approx(7.0), "10 s turn minus 3 s busy"


def test_covered_time_merges_touching_and_nested_intervals() -> None:
    def span(start: float, end: float | None) -> Span:
        return Span(
            name="x",
            kind=SpanKind.MODEL,
            span_id="s",
            trace_id="t",
            start_time=start,
            end_time=end,
        )

    assert Tracer.covered_time([]) == pytest.approx(0.0)
    assert Tracer.covered_time([span(0, 1), span(1, 2)]) == pytest.approx(2.0), "touching"
    assert Tracer.covered_time([span(0, 5), span(1, 2)]) == pytest.approx(5.0), "nested"
    assert Tracer.covered_time([span(0, 1), span(5, 6)]) == pytest.approx(2.0), "disjoint"
    assert Tracer.covered_time([span(2, 3), span(0, 1)]) == pytest.approx(2.0), "unsorted"
    assert Tracer.covered_time([span(0, 1), span(2, None)]) == pytest.approx(1.0), "unfinished"
