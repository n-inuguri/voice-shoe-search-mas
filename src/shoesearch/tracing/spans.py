"""Spans: the timed, nested record of what a turn actually did.

A span is one unit of work with a name, a start and end, attributes, and a
**parent**. The nesting is the point. A flat log says a turn took 8.4 s; a
tree says 8.0 s of that was two model calls, retrieval cost under a
millisecond, and the remainder is orchestration overhead:

    turn
    |- intent.classify              0.01 s
    |- llm.call  purpose=tool_choice 3.1 s  tokens=412
    |- tool.search_text             0.9 ms
    `- llm.call  purpose=reply       4.9 s  tokens=388

That subtraction -- the turn span minus the sum of its children -- is the
framework-overhead measurement CLAUDE.md asks for, and it is what the D13
LangGraph spike needs on its first day. H3 (time to first response) and H6
(success per second and per unit of compute) both rest on it too.

**Parents are explicit, not inferred from context.** The obvious approach is
`contextvars`, which OpenTelemetry uses. It misattributes across async
generators: a generator resumed from somewhere else sees the consumer's
context, and ``Architecture.respond()`` is an async generator. Latency
attribution is a headline result, so it does not rest on that. The tracer
keeps its own stack instead. That is safe for a linear turn, because a session
is driven by one task at a time; it is not safe under fan-out, which is why
``Tracer.branch()`` hands each branch its own stack (D19, D20).

Attribute names follow OpenTelemetry's GenAI semantic conventions so the
export in ``otel.py`` is a rename-free mapping.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class SpanKind(StrEnum):
    """What produced the span. D10: one span per agent, tool and model call."""

    SESSION = "session"
    TURN = "turn"
    AGENT = "agent"
    TOOL = "tool"
    MODEL = "model"
    INTERNAL = "internal"


#: Marks a span as **measurement apparatus** rather than work the system did:
#: the simulated shopper thinking, principally. Such a span sits inside the
#: session but between turns, so it is not a root and ``startup_spans`` cannot
#: catch it. Left in, an LLM shopper taking a second to decide what to say next
#: is charged to the architecture as orchestration overhead -- which read as
#: V0, a pipeline that makes no model call at all, spending 8.8 s per session
#: on orchestration. Same failure as the warm-up, same remedy.
APPARATUS_ATTRIBUTE = "eval.apparatus"


@dataclass
class Span:
    """One timed unit of work."""

    name: str
    kind: SpanKind
    span_id: str
    trace_id: str
    parent_id: str | None = None
    start_time: float = 0.0
    end_time: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    #: "ok" until something raises inside the span.
    status: str = "ok"
    error: str | None = None

    @property
    def duration_s(self) -> float:
        if self.end_time is None:
            return 0.0
        return self.end_time - self.start_time

    def set(self, **attributes: Any) -> Span:
        """Attach attributes after the span has opened, e.g. token counts."""
        self.attributes.update(attributes)
        return self

    def as_dict(self) -> dict:
        payload = asdict(self)
        payload["kind"] = str(self.kind)
        payload["duration_s"] = self.duration_s
        return payload


class Tracer:
    """Collects spans for one session, with an explicit parent stack.

    Not thread-safe by design: one session is driven by one task, and making
    it thread-safe would mean the implicit context propagation this exists to
    avoid. Use one tracer per session.
    """

    def __init__(self, trace_id: str | None = None, clock: Any = time.perf_counter) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex
        self.spans: list[Span] = []
        self._stack: list[Span] = []
        self._clock = clock

    @property
    def current(self) -> Span | None:
        return self._stack[-1] if self._stack else None

    def branch(self, parent: Span | None = None) -> Tracer:
        """A view on this trace with its own parent stack, for one branch (D20).

        The view shares this tracer's span list and trace id, so everything
        still lands in one tree, but it carries a **separate** stack anchored
        at ``parent`` (the currently open span by default).

        This exists because one shared stack cannot survive fan-out. With four
        specialists running at once, the M1 tracer parented **1 of 4** agent
        spans to the turn span -- in sync nodes on four OS threads *and* in
        async nodes on one thread interleaved at await points. So it was never
        a threading bug: concurrent branches push and pop a single stack in an
        order nobody controls, and whichever span happens to be on top becomes
        the parent. The spans still all appear and the tree is merely wrong,
        which is the dangerous shape, because every latency attribution built
        on it (H3, H6, and the framework-overhead subtraction of D13) would be
        quietly false rather than visibly broken.

        Give each concurrent branch its own view and parents stay explicit,
        which is what D19 chose over ambient context propagation.

        Concurrency: a view only ever appends to the shared list, which is
        atomic, and reads its own stack. Two views must not be used from the
        same branch, and one view must not be shared between branches -- that
        is the bug this fixes, reintroduced.
        """
        view = Tracer(trace_id=self.trace_id, clock=self._clock)
        view.spans = self.spans
        anchor = parent if parent is not None else self.current
        view._stack = [anchor] if anchor is not None else []
        return view

    @contextmanager
    def span(
        self, name: str, kind: SpanKind = SpanKind.INTERNAL, **attributes: Any
    ) -> Iterator[Span]:
        """Open a span as a child of whatever is currently open."""
        span = Span(
            name=name,
            kind=kind,
            span_id=uuid.uuid4().hex[:16],
            trace_id=self.trace_id,
            parent_id=self.current.span_id if self.current else None,
            start_time=self._clock(),
            attributes=dict(attributes),
        )
        self.spans.append(span)
        self._stack.append(span)
        try:
            yield span
        except Exception as exc:
            # Record the failure on the span, then let it propagate. A tracer
            # that swallowed exceptions would change the behaviour it measures.
            span.status = "error"
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span.end_time = self._clock()
            self._stack.pop()

    # --- reading the trace back ------------------------------------------

    def children_of(self, span: Span) -> list[Span]:
        return [s for s in self.spans if s.parent_id == span.span_id]

    def roots(self) -> list[Span]:
        return [s for s in self.spans if s.parent_id is None]

    def of_kind(self, kind: SpanKind) -> list[Span]:
        return [s for s in self.spans if s.kind is kind]

    def total_time(self, kind: SpanKind) -> float:
        return sum(s.duration_s for s in self.of_kind(kind))

    def self_time(self, span: Span) -> float:
        """A span's own time: its duration minus its direct children's.

        This is the framework-overhead number. On a turn span it is everything
        the orchestration did that was not a model or tool call.
        """
        return max(0.0, span.duration_s - sum(c.duration_s for c in self.children_of(span)))

    def startup_spans(self) -> list[Span]:
        """Warm-ups: INTERNAL spans at the root, outside every turn.

        ``encoder.warm``, ``stt.warm`` and ``tts.warm`` exist precisely to move
        a model load out of the first turn, so they are roots by construction.
        Any INTERNAL span that belongs to the work of a turn is nested inside
        it and is not a root, which is what makes this test reliable rather
        than a name match.
        """
        return [
            s
            for s in self.roots()
            if s.kind is SpanKind.INTERNAL and not s.attributes.get(APPARATUS_ATTRIBUTE)
        ]

    def apparatus_spans(self) -> list[Span]:
        """The **outermost** spans the evaluation produced, not the system.

        Outermost only, because these durations get summed and subtracted: an
        apparatus span's children are apparatus too, and counting a shopper's
        model call as well as the shopper turn that contains it subtracts the
        same seconds twice.
        """
        flagged = {s.span_id for s in self.spans if s.attributes.get(APPARATUS_ATTRIBUTE)}
        return [s for s in self.spans if s.span_id in flagged and s.parent_id not in flagged]

    @staticmethod
    def covered_time(spans: Iterable[Span]) -> float:
        """Wall-clock seconds during which **at least one** of these was open.

        Summing durations is only right when nothing overlaps. Under fan-out
        it double-counts: V2's first smoke run reported 37,466 ms of model time
        against 24,237 ms of wall time, and the overhead subtraction went
        negative and clamped to zero -- so the framework-overhead number D13
        rests on read 0.0 ms for exactly the variants it was added to measure.

        Merging the intervals gives the quantity the subtraction actually
        wants: how much of the turn had a model or tool call in flight. The
        *sum* is still worth reporting separately, as ``model_work_s``, because
        it is the quantity a hosted API would bill and the ratio between the
        two is how much concurrency was really achieved.
        """
        intervals = sorted((s.start_time, s.end_time) for s in spans if s.end_time is not None)
        total = 0.0
        start = end = None
        for span_start, span_end in intervals:
            if end is None or span_start > end:
                if end is not None:
                    total += end - start
                start, end = span_start, span_end
            else:
                end = max(end, span_end)
        if end is not None:
            total += end - start
        return total

    def rollup(self) -> dict:
        """Per-session totals, as the harness and run store record them."""
        turns = self.of_kind(SpanKind.TURN)
        model_spans = [
            s for s in self.of_kind(SpanKind.MODEL) if not s.attributes.get(APPARATUS_ATTRIBUTE)
        ]
        # Startup is separated before anything else is computed. Left in, a
        # 5.6 s encoder warm-up lands in wall time with no model or tool span
        # to account for it, and is therefore reported as *orchestration
        # overhead* -- the one number the architecture comparison turns on.
        startup = self.covered_time(self.startup_spans())
        # Apparatus comes off for the same reason startup does: it is time the
        # session span contains but the system under test did not spend.
        apparatus = self.covered_time(self.apparatus_spans())
        wall = self.covered_time(self.roots()) - startup - apparatus
        tool_spans = self.of_kind(SpanKind.TOOL)
        # Elapsed, not summed: see covered_time. Identical for a linear turn,
        # which is why every pre-V2 number is unaffected.
        model_time = self.covered_time(model_spans)
        tool_time = self.covered_time(tool_spans)
        # Both kinds unioned together, not the two unions added: in a fan-out
        # one branch's model call can overlap another's tool call, and adding
        # the two would charge that overlap twice and drive overhead negative
        # again. Overhead is the turn time with *nothing* in flight.
        busy = self.covered_time([*model_spans, *tool_spans])
        model_work = sum(s.duration_s for s in model_spans)
        tool_work = sum(s.duration_s for s in tool_spans)
        return {
            "trace_id": self.trace_id,
            "spans": len(self.spans),
            "turns": len(turns),
            "startup_s": startup,
            "apparatus_s": apparatus,
            "wall_time_s": wall,
            "model_time_s": model_time,
            "tool_time_s": tool_time,
            # Summed rather than elapsed: what the work would cost on a hosted
            # API, and what a fan-out inflates while wall time stays put.
            "model_work_s": model_work,
            "tool_work_s": tool_work,
            # How much concurrency was actually achieved: 1.0 is fully
            # serialised, 2.0 is two branches overlapping completely. Ollama
            # does overlap requests to different models, so this reads above
            # 1.0 locally (1.63x to 1.75x on V2) -- which is the number to put
            # beside any multi-agent latency claim from this machine, in place
            # of an assumption about what the server does.
            "model_concurrency": (model_work / model_time) if model_time else 0.0,
            # What the orchestration itself cost: turn time with neither a
            # model nor a tool call in flight.
            "overhead_s": max(0.0, wall - busy),
            "model_calls": len(model_spans),
            # ``model_tokens`` stays the sum, because every run file on disk
            # and every figure already published reads it. The split is added
            # beside it rather than replacing it.
            "model_tokens": sum(
                int(s.attributes.get("gen_ai.usage.input_tokens", 0))
                + int(s.attributes.get("gen_ai.usage.output_tokens", 0))
                for s in model_spans
            ),
            # **Input and output are not interchangeable once a run is paid
            # for.** Hosted models price them up to 5x apart, so a summed
            # figure cannot be turned into a cost, and the summing happened
            # here rather than at the source: the spans have carried both all
            # along. Free locally, which is why nobody noticed.
            "model_input_tokens": sum(
                int(s.attributes.get("gen_ai.usage.input_tokens", 0)) for s in model_spans
            ),
            "model_output_tokens": sum(
                int(s.attributes.get("gen_ai.usage.output_tokens", 0)) for s in model_spans
            ),
            "model_cost_usd": sum(
                float(s.attributes.get("gen_ai.usage.cost_usd", 0.0)) for s in model_spans
            ),
            "errors": sum(1 for s in self.spans if s.status == "error"),
        }

    def to_jsonl(self, path: Path) -> Path:
        """Append this trace's spans to a JSONL file. No OTel involved."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for span in self.spans:
                handle.write(json.dumps(span.as_dict()) + "\n")
        return path

    def tree(self) -> str:
        """The trace as an indented tree, for reading in a terminal."""
        lines: list[str] = []

        def walk(span: Span, depth: int) -> None:
            attrs = ""
            if span.kind is SpanKind.MODEL:
                tokens = int(span.attributes.get("gen_ai.usage.input_tokens", 0)) + int(
                    span.attributes.get("gen_ai.usage.output_tokens", 0)
                )
                purpose = span.attributes.get("gen_ai.operation.name", "")
                attrs = f"  purpose={purpose} tokens={tokens}"
            marker = " [error]" if span.status == "error" else ""
            lines.append(
                f"{'  ' * depth}{span.name:<34}{span.duration_s * 1000:>9.1f} ms{attrs}{marker}"
            )
            for child in self.children_of(span):
                walk(child, depth + 1)

        for root in self.roots():
            walk(root, 0)
        return "\n".join(lines)


class NullTracer(Tracer):
    """A tracer that records nothing, for callers that do not want a trace.

    Subclasses rather than duplicating the interface, so an untraced run
    cannot drift from a traced one.
    """

    @contextmanager
    def span(
        self, name: str, kind: SpanKind = SpanKind.INTERNAL, **attributes: Any
    ) -> Iterator[Span]:
        yield Span(name=name, kind=kind, span_id="", trace_id="", start_time=0.0, end_time=0.0)

    def branch(self, parent: Span | None = None) -> Tracer:
        """Itself: there is nothing to keep separate when nothing is recorded.

        Returning a real view would be worse than useless -- an untraced run
        would start allocating tracers per branch, so the traced and untraced
        paths would differ in exactly the place fan-out is being measured.
        """
        return self
