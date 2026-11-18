"""Trace spans for agent, tool and model calls (D10).

The tracer itself is framework-free and is the source of truth; the
OpenTelemetry export (D19) is an optional sink imported on demand, so nothing
here depends on OTel being installed.
"""

from shoesearch.tracing.spans import NullTracer, Span, SpanKind, Tracer

__all__ = ["NullTracer", "Span", "SpanKind", "Tracer", "console_exporter", "export_to_otel"]


def __getattr__(name: str):  # noqa: ANN202 - lazy re-export
    """Import the OTel sink only when it is actually asked for."""
    if name in {"export_to_otel", "console_exporter"}:
        from shoesearch.tracing import otel

        return getattr(otel, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
