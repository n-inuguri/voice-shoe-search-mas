"""The model router: one entry point for every LLM and VLM call.

Nothing in the system calls a model directly. That is what makes latency,
token counts and cost attributable per architecture, and what will let a
hosted backend be spend-capped in one place later.

M1 ships the router and a deterministic fake backend only. Ollama and hosted
backends arrive in M2, behind this same interface.

Every call is recorded in :attr:`ModelRouter.calls`. That record is the seed of
the trace span described in D10: when tracing lands it will wrap this same
point, not a new one.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from shoesearch.llm.spend import SpendMeter
from shoesearch.tracing import NullTracer, Span, SpanKind, Tracer


@dataclass(frozen=True)
class ModelResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    #: What this one call cost, in USD, **as the provider reported it**, not as
    #: a local price table computed it. Zero for every local backend, which is
    #: a measurement there rather than a gap: Ollama costs nothing per call.
    #: A hosted backend that cannot report a cost leaves this 0.0 and says so,
    #: because a fabricated number is worse than an absent one (D59).
    cost_usd: float = 0.0
    #: Which upstream actually served the call. One OpenRouter model name can
    #: route to several providers at different quantisations, so a run that
    #: does not record this cannot be reproduced (see `OpenRouterBackend`).
    provider: str = ""
    #: How many of `completion_tokens` the model spent thinking, as the
    #: provider reported them. This is the only way to tell a model that is
    #: reasoning when it was told not to from one that is merely verbose, and
    #: the two have the same signature in a token total. Asking for reasoning
    #: to be *excluded* hides the text and still bills the tokens, so a run
    #: that does not record this cannot say which of the two it measured.
    #: Zero for every local backend, which is a measurement, not a gap.
    reasoning_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class CallRecord:
    """One model call, as the trace will eventually record it."""

    model: str
    purpose: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cost_usd: float = 0.0
    provider: str = ""
    reasoning_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@runtime_checkable
class LLMBackend(Protocol):
    name: str

    def complete(self, prompt: str, **options: object) -> ModelResponse: ...


def count_tokens(text: str) -> int:
    """A rough word-ish token count.

    Deliberately crude: it exists so the fake backend reports plausible
    numbers. Real backends report their own counts, which is what gets used in
    any published figure.
    """
    return len(re.findall(r"\w+|[^\w\s]", text))


class FakeLLM:
    """A deterministic stand-in, so V1 can be built and tested without Ollama.

    Give it ``responses`` to replay in order, or a ``handler`` that maps a
    prompt to a reply. With neither, it echoes a fixed acknowledgement, which
    is enough to exercise the plumbing.
    """

    def __init__(
        self,
        responses: Sequence[str] | None = None,
        handler: Callable[[str], str] | None = None,
        name: str = "fake-llm",
        latency_s: float = 0.0,
    ) -> None:
        self.name = name
        self._responses = list(responses or [])
        self._handler = handler
        self._latency_s = latency_s
        self._index = 0
        self.prompts: list[str] = []

    def complete(self, prompt: str, **options: object) -> ModelResponse:
        self.prompts.append(prompt)
        started = time.perf_counter()
        if self._latency_s:
            time.sleep(self._latency_s)

        if self._handler is not None:
            text = self._handler(prompt)
        elif self._responses:
            text = self._responses[min(self._index, len(self._responses) - 1)]
            self._index += 1
        else:
            text = "ok"

        return ModelResponse(
            text=text,
            model=self.name,
            prompt_tokens=count_tokens(prompt),
            completion_tokens=count_tokens(text),
            latency_s=time.perf_counter() - started,
        )


class ModelRouter:
    """Routes a named role to a backend and records every call."""

    def __init__(
        self,
        backends: Mapping[str, LLMBackend],
        default: str | None = None,
        tracer: Tracer | None = None,
        meter: SpendMeter | None = None,
    ) -> None:
        if not backends:
            raise ValueError("the router needs at least one backend")
        self._backends = dict(backends)
        self._default = default or next(iter(self._backends))
        if self._default not in self._backends:
            raise KeyError(f"default backend {self._default!r} is not registered")
        self.calls: list[CallRecord] = []
        #: Every call emits a span here (D10). NullTracer when nobody is
        #: watching, so the traced and untraced paths cannot diverge.
        self.tracer: Tracer = tracer or NullTracer()
        #: The spend ceiling, when one is set. The router is the chokepoint
        #: every model call already passes through (CLAUDE.md), which makes it
        #: the one place a budget cannot be bypassed by a new caller.
        self._meter = meter

    @classmethod
    def with_fake(cls, tracer: Tracer | None = None, **kwargs: object) -> ModelRouter:
        """A router wired to a single fake backend. Used by the M1 stubs."""
        return cls({"default": FakeLLM(**kwargs)}, tracer=tracer)  # type: ignore[arg-type]

    def backend(self, role: str | None = None) -> LLMBackend:
        return self._backends[role or self._default]

    def branch(self, parent: Span | None = None) -> ModelRouter:
        """A router for one concurrent branch, sharing backends and accounting.

        Two branches calling one router would push and pop one parent stack in
        an order nobody controls, which is the D20 bug: the spans all appear
        and only the tree is wrong. Each branch takes a router whose tracer is
        a branch view anchored at ``parent``.

        What is shared matters as much as what is not. The **backends** are
        shared, because a second connection per branch would measure the
        connection. The **call list** is shared by reference, so
        ``call_count`` and ``total_tokens`` still total the whole turn however
        many branches ran -- a branch that counted its own calls would make a
        fan-out variant look cheaper than it is, which is the comparison this
        project exists to make.
        """
        view = ModelRouter(
            self._backends,
            default=self._default,
            tracer=self.tracer.branch(parent),
            # Shared by reference for the same reason the call list is: a
            # per-branch budget would let a fan-out variant spend N times the
            # ceiling, and V3 fans out five ways.
            meter=self._meter,
        )
        view.calls = self.calls
        return view

    def complete(
        self, prompt: str, role: str | None = None, purpose: str = "", **options: object
    ) -> ModelResponse:
        backend = self.backend(role)
        operation = purpose or (role or self._default)
        # GenAI semantic-convention attribute names, so the OTel export is a
        # rename-free mapping (D19).
        with self.tracer.span(
            "llm.call",
            SpanKind.MODEL,
            **{
                "gen_ai.operation.name": operation,
                "gen_ai.request.model": getattr(backend, "name", str(role or self._default)),
            },
        ) as span:
            response = backend.complete(prompt, **options)
            span.set(
                **{
                    "gen_ai.response.model": response.model,
                    "gen_ai.usage.input_tokens": response.prompt_tokens,
                    "gen_ai.usage.output_tokens": response.completion_tokens,
                    "gen_ai.usage.cost_usd": response.cost_usd,
                    "gen_ai.usage.reasoning_tokens": response.reasoning_tokens,
                }
            )
        self.calls.append(
            CallRecord(
                model=response.model,
                purpose=operation,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                latency_s=response.latency_s,
                cost_usd=response.cost_usd,
                provider=response.provider,
                reasoning_tokens=response.reasoning_tokens,
            )
        )
        if self._meter is not None:
            self._meter.record(response.cost_usd, response.provider)
        return response

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def total_tokens(self) -> int:
        return sum(call.total_tokens for call in self.calls)

    @property
    def prompt_tokens(self) -> int:
        return sum(call.prompt_tokens for call in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum(call.completion_tokens for call in self.calls)

    @property
    def total_cost_usd(self) -> float:
        """What the turn cost, summed from what each provider reported."""
        return sum(call.cost_usd for call in self.calls)

    def reset(self) -> None:
        self.calls.clear()


@dataclass
class Usage:
    """Per-session totals, the shape the eval harness reports."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    by_purpose: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_calls(cls, calls: Iterable[CallRecord]) -> Usage:
        usage = cls()
        for call in calls:
            usage.calls += 1
            usage.prompt_tokens += call.prompt_tokens
            usage.completion_tokens += call.completion_tokens
            usage.latency_s += call.latency_s
            usage.cost_usd += call.cost_usd
            usage.by_purpose[call.purpose] = usage.by_purpose.get(call.purpose, 0) + 1
        return usage

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens
