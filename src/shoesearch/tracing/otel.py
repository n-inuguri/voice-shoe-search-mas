"""Export our spans to OpenTelemetry (D19).

The trace is produced by ``spans.Tracer``, which has no OTel dependency. This
module replays a finished trace into the OTel SDK, so it can be viewed in
Jaeger or sent to any OTLP collector.

Replaying rather than recording directly into OTel is deliberate. OTel parents
spans through ``contextvars``; ``Architecture.respond()`` is an async
generator, and a generator resumed from elsewhere sees the consumer's context,
so spans opened inside it could be parented wrongly. Our tracer already knows
every parent exactly, so the export sets parents explicitly from the recorded
ids and never consults OTel's context at all. Latency attribution is a
headline result (H3, H6), so it does not depend on a mechanism with that
failure mode.

Attribute names already follow the GenAI semantic conventions, so the mapping
is a rename-free copy.

Usage::

    from shoesearch.tracing import Tracer, export_to_otel, console_exporter

    tracer = Tracer()
    ...
    export_to_otel(tracer, console_exporter())
"""

from __future__ import annotations

from typing import Any

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

from shoesearch.tracing.spans import Span, SpanKind, Tracer

SERVICE_NAME = "shoesearch"

#: Our span kinds mapped onto OTel's much smaller set. OTel has no notion of
#: "this was a model call", so the real kind is kept as an attribute too.
_OTEL_KIND = {
    SpanKind.MODEL: otel_trace.SpanKind.CLIENT,
    SpanKind.TOOL: otel_trace.SpanKind.CLIENT,
    SpanKind.SESSION: otel_trace.SpanKind.SERVER,
    SpanKind.TURN: otel_trace.SpanKind.SERVER,
}


def console_exporter() -> SpanExporter:
    """Prints spans as JSON. Enough to see a trace without running a collector."""
    return ConsoleSpanExporter()


def build_provider(exporter: SpanExporter, service_name: str = SERVICE_NAME) -> TracerProvider:
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider


def _as_int(value: str, width: int) -> int:
    """Our ids are hex strings; OTel wants ints of a fixed width.

    Masked rather than reduced modulo, so an id that already fits round-trips
    byte for byte: the hex in the JSONL is the hex Jaeger shows, which is what
    makes the two views correlatable. Only a genuine zero is replaced, since
    OTel reserves it as "invalid".
    """
    try:
        number = int(value, 16)
    except ValueError:
        number = abs(hash(value))
    return (number & ((1 << width) - 1)) or 1


def _context_for(span: Span, trace_id: int) -> SpanContext:
    return SpanContext(
        trace_id=trace_id,
        span_id=_as_int(span.span_id, 64),
        is_remote=False,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )


def export_to_otel(
    tracer: Tracer,
    exporter: SpanExporter | None = None,
    service_name: str = SERVICE_NAME,
    provider: TracerProvider | None = None,
) -> TracerProvider:
    """Replay a finished trace into OTel, preserving the recorded parents.

    Returns the provider so the caller can shut it down, which is what
    flushes a batching exporter.
    """
    provider = provider or build_provider(exporter or console_exporter(), service_name)
    otel_tracer = provider.get_tracer(service_name)
    trace_id = _as_int(tracer.trace_id, 128)

    by_id = {span.span_id: span for span in tracer.spans}

    # Parents before children, so a parent's context always exists already.
    def depth(span: Span) -> int:
        levels, cursor = 0, span
        while cursor.parent_id and cursor.parent_id in by_id:
            cursor = by_id[cursor.parent_id]
            levels += 1
        return levels

    contexts: dict[str, SpanContext] = {}
    for span in sorted(tracer.spans, key=depth):
        parent_context = contexts.get(span.parent_id) if span.parent_id else None
        attributes: dict[str, Any] = {
            str(key): value for key, value in span.attributes.items() if value is not None
        }
        attributes["shoesearch.span_kind"] = str(span.kind)
        attributes["shoesearch.duration_s"] = span.duration_s

        otel_span = otel_tracer.start_span(
            span.name,
            context=(
                otel_trace.set_span_in_context(NonRecordingSpan(parent_context))
                if parent_context
                else otel_trace.set_span_in_context(None)
            ),
            kind=_OTEL_KIND.get(span.kind, otel_trace.SpanKind.INTERNAL),
            attributes=attributes,
            start_time=int(span.start_time * 1e9),
        )
        # Force the ids so the exported tree matches the recorded one exactly.
        otel_span._context = _context_for(span, trace_id)  # noqa: SLF001
        contexts[span.span_id] = otel_span.get_span_context()

        if span.status == "error":
            otel_span.set_status(otel_trace.Status(otel_trace.StatusCode.ERROR, span.error or ""))
        otel_span.end(end_time=int((span.end_time or span.start_time) * 1e9))

    return provider
