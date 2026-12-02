"""One hosted model behind the router's ``LLMBackend`` protocol.

This exists for one job: the hosted reference run that asks whether this
study's negative result is about *architecture* or about an 8B model. Every
figure in the project is currently a figure about ``qwen3:8b`` on one laptop,
and that is the largest stated limit on the findings.

**Three things here are not conveniences.**

1. **The provider is pinned.** One OpenRouter model name routes to several
   upstreams at several prices, which in practice means several quantisations
   and therefore several different models answering to one name. An unpinned
   run is irreproducible and silently so: nothing errors, the numbers simply
   are not about a single system. ``allow_fallbacks`` is off for the same
   reason, and the provider that actually served each call is recorded rather
   than assumed.

2. **Cost comes from the provider, never from a local price table.** The
   response carries ``usage.cost`` in dollars. A table in this repo would go
   stale the week after it was written, and quoting a stale price beside a real
   measurement is precisely the citation-error class D53 is about. If the
   provider reports no cost, this records ``0.0`` and the caller can see that
   it is absent; it does not invent one (D59's lesson, that a zero which looks
   measured is the most dangerous default available, is why the field is
   reported separately rather than folded into a total).

3. **Transient provider failures are retried, and the retries are counted.**
   A hosted provider is a shared pool: it rate-limits (429) and times out
   (504) for reasons that have nothing to do with the request. Without a
   retry a single such blip aborts the batch, and because the harness writes
   its run file at the end, the whole arm is lost. Two of the ladder's three
   rungs died this way on 2026-12-01, at 95/120 and 105/120 sessions. A retry
   can only turn an aborted run into a completed one: it cannot change what a
   successful call returned, so the arms stay comparable. ``retries_used`` is
   recorded all the same, because a retried call waited through its backoff
   and its ``latency_s`` is therefore not a clean reading of the model.

4. **What the model actually accepted is recorded, not assumed.** The local
   backend sets ``temperature=0`` and thinking off, deliberately, because a
   variant that answers differently each run cannot be compared with anything.
   Several current frontier models reject one or both. Rather than silently
   dropping the setting, ``resolved_options`` reports what was sent, so the
   run file can say what each arm really ran. That is D24's discipline: record
   the miss rather than retune until it disappears.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

from shoesearch.llm.router import ModelResponse

DEFAULT_HOST = "https://openrouter.ai/api/v1"

#: Read from the environment, never from a tracked file. The repository is
#: public and constraint 5 forbids committing credentials.
API_KEY_ENV = "OPENROUTER_API_KEY"


#: Statuses that say "the pool is busy", not "the request is wrong". A 429 is
#: an upstream shared-pool limit and a 5xx is the provider failing; both clear
#: on their own. Everything else (401, 400, 404) is a defect in the call and
#: retrying it only wastes time and money.
#:
#: 520 to 527 are **Cloudflare's** origin-failure codes, not HTTP's. Cloudflare
#: sits in front of several OpenRouter providers, so they arrive here routinely,
#: and leaving them out killed two ladder rungs on 2026-12-01: each body carried
#: a ``previous_errors`` entry naming a 429 or a 504, both already in this set,
#: so the retry had waited out the real failure and then raised on the wrapper.
#: The standard transient set is not the same thing as a given provider's
#: transient vocabulary, which is why `is_transient` also reads inside the body.
TRANSIENT_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504} | set(range(520, 528)))


def is_transient(status: int | None, upstream_statuses: Sequence[int] = ()) -> bool:
    """Whether a failure is worth waiting out. ``None`` means a network error.

    ``upstream_statuses`` are the codes OpenRouter reports under
    ``metadata.previous_errors``: what the provider actually hit before its
    edge wrapped it in a code of its own. An unrecognised wrapper around a
    failure we do know is still that failure, so it is still worth waiting out.
    """
    if status is None or status in TRANSIENT_STATUSES:
        return True
    return any(code in TRANSIENT_STATUSES for code in upstream_statuses)


def upstream_statuses(detail: object) -> tuple[int, ...]:
    """The provider-side codes inside an OpenRouter error body, if it has any."""
    if not isinstance(detail, dict):
        return ()
    metadata = detail.get("metadata")
    previous = metadata.get("previous_errors") if isinstance(metadata, dict) else None
    if not isinstance(previous, list):
        return ()
    return tuple(
        entry["code"]
        for entry in previous
        if isinstance(entry, dict) and isinstance(entry.get("code"), int)
    )


#: A 402 means one of two unrelated things and the difference decides whether
#: waiting helps. `in_flight_budget_exhausted` is reservations colliding and
#: clears on its own; anything else is the account being out of money, which no
#: amount of retrying fixes. Both arrive as 402 and both mention credits, which
#: cost two debugging sessions on 2026-12-02 before the balance was measured
#: rather than inferred from the message.
OUT_OF_CREDIT = 402


def is_out_of_credit(status: int | None, detail: object) -> bool:
    """Whether a failure means the account has no money, not that it is busy."""
    if status != OUT_OF_CREDIT:
        return False
    if not isinstance(detail, dict):
        return True
    metadata = detail.get("metadata")
    reason = metadata.get("reason") if isinstance(metadata, dict) else None
    return reason != "in_flight_budget_exhausted"


class OpenRouterError(RuntimeError):
    """A request failed in a way the caller cannot recover from."""

    def __init__(
        self,
        message: str,
        status: int | None = None,
        upstream: Sequence[int] = (),
        detail: object = None,
    ) -> None:
        super().__init__(message)
        #: The parsed `error` object, where there was one, so a caller can ask
        #: what *kind* of failure this was without parsing the message text.
        self.detail = detail
        #: The HTTP status, where there was one, so the retry loop can tell a
        #: busy pool from a malformed request without parsing the message.
        self.status = status
        #: The provider's own codes from `metadata.previous_errors`, so a
        #: wrapper code this set does not recognise can still be judged on the
        #: failure it is wrapping.
        self.upstream = tuple(upstream)


class OpenRouterBackend:
    """One hosted model, with its provider pinned and its cost recorded."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        host: str = DEFAULT_HOST,
        timeout_s: float = 180.0,
        providers: tuple[str, ...] = (),
        options: dict[str, Any] | None = None,
        reasoning: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        retries: int = 8,
        backoff_s: float = 5.0,
        max_backoff_s: float = 120.0,
        sleep=time.sleep,  # noqa: ANN001 - injected so the tests do not wait
    ) -> None:
        self.name = model
        self.model = model
        self.host = host.rstrip("/")
        self.timeout_s = timeout_s
        #: Upstreams this model may be served by, in order. Empty means
        #: OpenRouter chooses, which is fine for a smoke test and wrong for a
        #: measurement: see the module docstring.
        self.providers = tuple(providers)
        #: ``temperature=0`` for the same reason the local backend sets it.
        #: Arms whose model rejects it pass ``options={"temperature": None}``
        #: and the key is dropped, which the run file then records.
        self.options = {"temperature": 0.0, **(options or {})}
        #: Thinking control. ``None`` sends nothing (the model's default).
        #: ``{"enabled": False}`` asks for it off, which only some models obey.
        self.reasoning = reasoning
        #: A ceiling on the completion, which does two separate jobs. OpenRouter
        #: *reserves* credit against the worst case before a call runs, and with
        #: no ceiling that worst case is the model's whole completion window:
        #: `qwen3-235b-a22b-2507` advertises 235,929 tokens and its requests were
        #: refused outright on 2026-12-02 while the cheaper rungs, whose windows
        #: are far smaller, ran untouched. It also bounds a model that does not
        #: stop: 31 of 458 calls on that rung generated to the pinned endpoint's
        #: 16,384-token ceiling and were cut off mid-answer, which is a failure
        #: that is billed, slow and shaped like a result.
        self.max_tokens = max_tokens
        #: How many times a transient failure is waited out before the batch
        #: is allowed to die. Eight attempts, doubling from 5 s and capped at
        #: ``max_backoff_s`` each, is about nine minutes of patience in total.
        #: Five attempts over two minutes was the first guess and it was not
        #: enough: DeepInfra rate-limits its shared pool for minutes at a time,
        #: which killed a rung at 30 of 120 sessions on 2026-12-01. The cap
        #: exists so the patience is spread over many attempts rather than
        #: spent on one very long sleep that cannot react to recovery.
        self.retries = retries
        self.backoff_s = backoff_s
        self.max_backoff_s = max_backoff_s
        self._sleep = sleep
        #: Counted, not swallowed: a retried call waited through its backoff,
        #: so its latency is not a clean reading of the model. The run file
        #: records this per arm.
        self.retries_used = 0
        self._api_key = api_key if api_key is not None else os.environ.get(API_KEY_ENV, "")
        if not self._api_key:
            raise OpenRouterError(
                f"no API key: set {API_KEY_ENV} in the environment. "
                "Do not put a key in a tracked file; this repository is public."
            )

    @property
    def resolved_options(self) -> dict[str, Any]:
        """Exactly what this backend sends, for the run file to record."""
        resolved: dict[str, Any] = {
            "model": self.model,
            "providers": list(self.providers),
            **{k: v for k, v in self.options.items() if v is not None},
        }
        if self.reasoning is not None:
            resolved["reasoning"] = self.reasoning
        if self.max_tokens is not None:
            resolved["max_tokens"] = self.max_tokens
        resolved["retries"] = self.retries
        return resolved

    def _payload(self, prompt: str, **options: object) -> dict[str, Any]:
        merged = {**self.options, **options}
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            # Ask for the cost and native token counts back on the response
            # rather than reconstructing either locally.
            "usage": {"include": True},
            **{k: v for k, v in merged.items() if v is not None},
        }
        if self.reasoning is not None:
            payload["reasoning"] = self.reasoning
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if self.providers:
            payload["provider"] = {
                "order": list(self.providers),
                "allow_fallbacks": False,
            }
        return payload

    def complete(self, prompt: str, **options: object) -> ModelResponse:
        started = time.perf_counter()
        body = self._post("/chat/completions", self._payload(prompt, **options))
        latency = time.perf_counter() - started

        choices = body.get("choices") or []
        if not choices:
            raise OpenRouterError(f"no choices in response: {json.dumps(body)[:400]}")
        text = str((choices[0].get("message") or {}).get("content") or "")

        usage = body.get("usage") or {}
        return ModelResponse(
            text=text,
            model=str(body.get("model", self.model)),
            # The provider's own counts, as the local backend also insists on:
            # these end up in published figures.
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            latency_s=latency,
            cost_usd=float(usage.get("cost", 0.0) or 0.0),
            # Reasoning is counted *inside* `completion_tokens`, not beside
            # it, so a model that thinks when it was told not to looks exactly
            # like a verbose one in the total. `qwen3-235b-a22b-2507` does not
            # list `reasoning` among its supported parameters at all, so the
            # arm's `reasoning: {enabled: false}` is dropped for it; whether
            # that matters is a measurement, and this is the field that makes
            # it one. Absent for providers that do not report it, which reads
            # as 0 -- so a 0 here means "not reported" as well as "none", and
            # only a non-zero value is evidence.
            reasoning_tokens=int(
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
            ),
            provider=str(body.get("provider", "") or ""),
        )

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one call, waiting out a busy pool but not a bad request."""
        for attempt in range(self.retries + 1):
            try:
                return self._post_once(path, payload)
            except OpenRouterError as error:
                last = error
                if is_out_of_credit(error.status, error.detail):
                    # Say the one thing that is true and actionable. Both kinds
                    # of 402 mention credits in their remedy hint, and reading
                    # the hint instead of measuring the balance cost two
                    # debugging sessions.
                    raise OpenRouterError(
                        "OpenRouter has no credit left for this account. This is not "
                        "the key's spending limit, which is a cap and not a balance: "
                        "check the balance, not `limit_remaining`. Retrying cannot "
                        f"help. Original: {error}",
                        status=error.status,
                        detail=error.detail,
                    ) from error
                if attempt == self.retries or not is_transient(error.status, error.upstream):
                    raise
            # Exponential, with jitter so three variants backing off together
            # do not synchronise onto the same retry instant.
            delay = min(self.backoff_s * 2**attempt, self.max_backoff_s)
            delay *= 0.5 + random.random()  # noqa: S311
            self.retries_used += 1
            print(
                f"  openrouter: {last} -- retry {attempt + 1}/{self.retries} "
                f"in {delay:.0f}s",
                flush=True,
            )
            self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def _post_once(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(  # noqa: S310 - fixed https scheme above
            f"{self.host}{path}",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:  # noqa: S310
                body = json.loads(response.read().decode())
        except urllib.error.HTTPError as error:  # pragma: no cover - network path
            raw = error.read().decode(errors="replace")
            # Parse before truncating: the code worth retrying on may be the
            # one inside `previous_errors`, and 400 characters would cut it off.
            try:
                inner = json.loads(raw).get("error")
            except (ValueError, AttributeError):
                inner = None
            raise OpenRouterError(
                f"HTTP {error.code} from OpenRouter: {raw[:400]}",
                status=error.code,
                upstream=upstream_statuses(inner),
                detail=inner,
            ) from error
        except urllib.error.URLError as error:  # pragma: no cover - network path
            # No status at all: a timeout or a dropped connection, which is
            # the most transient failure there is.
            raise OpenRouterError(
                f"could not reach OpenRouter: {error.reason}", status=None
            ) from error
        except OSError as error:  # pragma: no cover - network path
            # `urlopen` wraps most failures in URLError, but a timeout on the
            # *read* is raised bare, as the builtin TimeoutError, which is an
            # OSError and not a URLError. That is the one failure a laptop
            # sleeping mid-call is guaranteed to produce, and on 2026-12-01 it
            # escaped the retry and killed a rung on wake. ConnectionReset
            # arrives the same way when a network changes underneath a call.
            raise OpenRouterError(
                f"connection failed mid-call: {error!r}", status=None
            ) from error
        # OpenRouter reports upstream failures as a 200 with an error object,
        # so a status check alone would let a failed call through as an empty
        # completion and quietly score it as a bad answer.
        if "error" in body and not body.get("choices"):
            # A 200 carrying an upstream failure. Rung 1 of the ladder died
            # here on a 504 that arrived with a 200 status, so the code to
            # retry on is the one *inside* the body, not the HTTP one.
            detail = body["error"]
            status = detail.get("code") if isinstance(detail, dict) else None
            raise OpenRouterError(
                f"OpenRouter returned an error: {json.dumps(detail)}",
                status=status if isinstance(status, int) else None,
                upstream=upstream_statuses(detail),
                detail=detail,
            )
        return body
