"""The hosted backend and the spend ceiling, pinned without a network call.

Every test here builds the payload or parses a canned body. Nothing reaches
OpenRouter, so the suite stays free and offline, which is the same contract
`test_ollama_backend` keeps.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shoesearch.config import load_config  # noqa: E402
from shoesearch.llm.openrouter import (  # noqa: E402
    OpenRouterBackend,
    OpenRouterError,
    is_transient,
    upstream_statuses,
)
from shoesearch.llm.spend import SpendExceeded, SpendMeter  # noqa: E402

KEY = "test-key-not-a-real-one"


def backend(**kwargs) -> OpenRouterBackend:  # noqa: ANN003
    """A backend that never waits, unless a test explicitly asks it to.

    The default is deliberate. `test_an_error_object_in_a_200_is_not_treated_
    as_a_reply` was written before the retry existed and feeds the backend a
    body carrying code 502, which the retry later made *transient*: the test
    went from one immediate call to nine calls over about eight minutes, kept
    passing because it still raised in the end, and added that time to every
    run of the suite. A test that cannot show you its meaning changed is the
    same shape as a control that cannot fail. Waiting is now opt-in, so no
    unit test can sleep for real by accident, and the one test about backoff
    passes its own `sleep` and keeps it.
    """
    kwargs.setdefault("backoff_s", 0.0)
    kwargs.setdefault("sleep", lambda _s: None)
    return OpenRouterBackend("qwen/qwen3-32b", api_key=KEY, **kwargs)


# --- the spend ceiling ------------------------------------------------------


def test_meter_accumulates_and_raises_once_the_ceiling_is_crossed() -> None:
    meter = SpendMeter(0.10)
    meter.record(0.04)
    meter.record(0.04)
    assert meter.spent_usd == pytest.approx(0.08)
    with pytest.raises(SpendExceeded):
        meter.record(0.05)


def test_meter_records_the_call_that_crossed_the_ceiling() -> None:
    """The money is already spent by the time the provider reports it.

    Rolling the call back out of the total would under-report the true spend,
    which is the figure that goes against the project's 100 USD cap.
    """
    meter = SpendMeter(0.10)
    with pytest.raises(SpendExceeded):
        meter.record(0.25)
    assert meter.spent_usd == pytest.approx(0.25)
    assert meter.calls == 1


def test_meter_treats_a_missing_cost_as_zero_rather_than_failing() -> None:
    """A provider that reports no cost must not crash a run mid-session."""
    meter = SpendMeter(1.0)
    meter.record(0.0)
    meter.record(None)  # type: ignore[arg-type]
    assert meter.spent_usd == 0.0
    assert meter.remaining_usd == pytest.approx(1.0)


def test_a_negative_ceiling_is_rejected() -> None:
    with pytest.raises(ValueError, match="negative"):
        SpendMeter(-1.0)


# --- the backend ------------------------------------------------------------


def test_missing_key_raises_rather_than_sending_an_unauthenticated_request() -> None:
    with pytest.raises(OpenRouterError, match="no API key"):
        OpenRouterBackend("qwen/qwen3-32b", api_key="")


def test_payload_pins_the_provider_and_disables_fallbacks() -> None:
    """An unpinned model name routes to several upstreams at several
    quantisations, so the run is irreproducible and nothing errors to say so."""
    payload = backend(providers=("DeepInfra",))._payload("hello")
    assert payload["provider"] == {"order": ["DeepInfra"], "allow_fallbacks": False}


def test_payload_omits_provider_when_none_is_pinned() -> None:
    assert "provider" not in backend()._payload("hello")


def test_payload_asks_for_usage_accounting() -> None:
    """Cost comes from the provider, never from a price table in this repo."""
    assert backend()._payload("hello")["usage"] == {"include": True}


def test_temperature_defaults_to_zero_as_the_local_backend_does() -> None:
    assert backend()._payload("hello")["temperature"] == 0.0


def test_temperature_can_be_omitted_for_models_that_reject_it() -> None:
    """Current frontier models 400 on `temperature`. Dropping the key is the
    only way to run them, and `resolved_options` records that it was dropped."""
    arm = backend(options={"temperature": None})
    assert "temperature" not in arm._payload("hello")
    assert "temperature" not in arm.resolved_options


def test_reasoning_is_sent_only_when_configured() -> None:
    assert "reasoning" not in backend()._payload("hello")
    off = backend(reasoning={"enabled": False})._payload("hello")
    assert off["reasoning"] == {"enabled": False}


def test_resolved_options_reports_what_the_arm_actually_sends() -> None:
    """What each arm really ran is a result, not a detail (D24's discipline)."""
    arm = backend(providers=("DeepInfra",), reasoning={"effort": "low"}, retries=5)
    assert arm.resolved_options == {
        "model": "qwen/qwen3-32b",
        "providers": ["DeepInfra"],
        "temperature": 0.0,
        "reasoning": {"effort": "low"},
        # How patient the arm was with a busy pool. Part of what it ran, so
        # it belongs here with the rest (2026-12-01).
        "retries": 5,
    }


def test_response_carries_the_split_tokens_cost_and_provider(monkeypatch) -> None:  # noqa: ANN001
    body = {
        "model": "qwen/qwen3-32b",
        "provider": "DeepInfra",
        "choices": [{"message": {"content": "a reply"}}],
        "usage": {"prompt_tokens": 412, "completion_tokens": 37, "cost": 0.000123},
    }
    arm = backend()
    monkeypatch.setattr(arm, "_post", lambda path, payload: body)
    response = arm.complete("hello")
    assert response.text == "a reply"
    assert response.prompt_tokens == 412
    assert response.completion_tokens == 37
    assert response.total_tokens == 449
    assert response.cost_usd == pytest.approx(0.000123)
    assert response.provider == "DeepInfra"


def test_a_missing_cost_reads_zero_rather_than_being_invented(monkeypatch) -> None:  # noqa: ANN001
    """D59: a zero that looks measured is dangerous, so cost stays its own
    field. Absent is reported as absent; nothing is reconstructed locally."""
    body = {
        "model": "qwen/qwen3-32b",
        "choices": [{"message": {"content": "x"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }
    arm = backend()
    monkeypatch.setattr(arm, "_post", lambda path, payload: body)
    assert arm.complete("hello").cost_usd == 0.0


def test_no_choices_raises_rather_than_scoring_an_empty_answer(monkeypatch) -> None:  # noqa: ANN001
    arm = backend()
    monkeypatch.setattr(arm, "_post", lambda path, payload: {"usage": {}})
    with pytest.raises(OpenRouterError, match="no choices"):
        arm.complete("hello")


class _FakeHTTPResponse:
    """The slice of the urlopen context manager `_post` actually uses."""

    def __init__(self, body: dict) -> None:
        self._payload = json.dumps(body).encode()

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def test_an_error_object_in_a_200_is_not_treated_as_a_reply(monkeypatch) -> None:  # noqa: ANN001
    """OpenRouter reports upstream failures as HTTP 200 with an error object.

    Without this check the call returns an empty completion and the harness
    scores it as a bad answer rather than a failed request, which would show
    up as the hosted model being worse than it is.
    """
    body = {"error": {"code": 502, "message": "upstream is down"}}
    monkeypatch.setattr(
        "shoesearch.llm.openrouter.urllib.request.urlopen",
        lambda request, timeout: _FakeHTTPResponse(body),  # noqa: ARG005
    )
    arm = backend()
    with pytest.raises(OpenRouterError, match="upstream is down"):
        arm.complete("hello")
    # A 502 inside a 200 is transient, so it is retried to exhaustion and then
    # raised. Asserted rather than assumed: without this the test passes
    # identically whether the retry runs 0 times or 8, which is how it came to
    # spend eight minutes of every suite run unnoticed.
    assert arm.retries_used == arm.retries


def test_post_sends_the_key_as_a_bearer_header(monkeypatch) -> None:  # noqa: ANN001
    seen: dict = {}

    def capture(request, timeout):  # noqa: ANN001, ANN202, ARG001
        seen["auth"] = request.get_header("Authorization")
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data.decode())
        return _FakeHTTPResponse(
            {"choices": [{"message": {"content": "ok"}}], "usage": {"cost": 0.0}}
        )

    monkeypatch.setattr("shoesearch.llm.openrouter.urllib.request.urlopen", capture)
    backend(providers=("DeepInfra",)).complete("hello")
    assert seen["auth"] == f"Bearer {KEY}"
    assert seen["url"].endswith("/chat/completions")
    assert seen["body"]["messages"] == [{"role": "user", "content": "hello"}]
    assert seen["body"]["provider"]["allow_fallbacks"] is False


def test_hosted_arm_keeps_the_talker_local_by_default(monkeypatch) -> None:  # noqa: ANN001
    """A scaling arm moves the reasoner only.

    The run script's own comment said "only the thinker is hosted", and the
    code did not do that: `talker_model` defaulted to the agent model, so the
    frontier arm would have put a $10/M model in the role whose whole premise
    is that it is cheap and fast. V2's measured latency advantage is the thing
    that arm exists to test, so hosting its talker would have deleted the
    result and billed for the privilege.
    """
    import eval.run_harness as harness

    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    config = load_config()
    arm = harness.HostedArm(model="qwen/qwen3-32b", talker_model=harness.LOCAL_TALKER)
    thinker, talker = harness.make_backends("openrouter", config, arm)
    assert thinker.name == "qwen/qwen3-32b"
    assert talker.name == config.llm.talker_model
    assert type(thinker).__name__ == "OpenRouterBackend"
    assert type(talker).__name__ == "OllamaBackend"


def test_hosted_arm_can_still_host_the_talker_explicitly(monkeypatch) -> None:  # noqa: ANN001
    import eval.run_harness as harness

    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    arm = harness.HostedArm(model="qwen/qwen3-32b", talker_model="qwen/qwen3-14b")
    thinker, talker = harness.make_backends("openrouter", load_config(), arm)
    assert (thinker.name, talker.name) == ("qwen/qwen3-32b", "qwen/qwen3-14b")
    assert type(talker).__name__ == "OpenRouterBackend"


def test_the_banner_names_the_hosted_model_not_the_fake_one() -> None:
    """A paid run must not announce a fake model.

    The first hosted smoke run printed "agents think with: the fake LLM" while
    spending real money, because the line branched on ollama-or-else. The run
    file was correct the whole time; the operator's log was not.
    """
    import argparse

    import eval.run_harness as harness

    config = load_config()
    arm = harness.HostedArm(model="anthropic/claude-sonnet-5.5", talker_model=harness.LOCAL_TALKER)
    args = argparse.Namespace(agent_backend="openrouter")
    line = harness.describe_thinker(args, config, arm)
    assert "anthropic/claude-sonnet-5.5" in line
    assert "OpenRouter" in line
    assert "fake" not in line
    # The talker is local, and the line must say so: it is the one fact that
    # distinguishes a one-variable scaling arm from a two-variable one.
    assert config.llm.talker_model in line


def test_the_banner_still_names_ollama_and_the_fake_backend() -> None:
    import argparse

    import eval.run_harness as harness

    config = load_config()
    ollama = harness.describe_thinker(argparse.Namespace(agent_backend="ollama"), config)
    assert config.llm.model in ollama and "Ollama" in ollama
    fake = harness.describe_thinker(argparse.Namespace(agent_backend="fake"), config)
    assert "fake" in fake


# --- waiting out a busy pool (2026-12-01) -----------------------------------


class _Flaky:
    """A ``_post_once`` stand-in that fails a fixed number of times first."""

    def __init__(self, failures: list[OpenRouterError]) -> None:
        self.failures = list(failures)
        self.calls = 0

    def __call__(self, path: str, payload: dict) -> dict:
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return {"ok": True}


def _retrying(**kwargs):  # noqa: ANN003, ANN202
    """A backend whose backoff does not actually wait."""
    return backend(backoff_s=0.0, sleep=lambda _s: None, **kwargs)


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, None])
def test_a_transient_failure_is_retried_and_then_succeeds(status: int | None) -> None:
    """429 and 5xx are the pool being busy, not the request being wrong.

    The ladder lost two rungs to exactly this on 2026-12-01, one to a 504 and
    one to a 429, both after more than an hour of successful calls.
    """
    api = _retrying()
    api._post_once = _Flaky([OpenRouterError("busy", status=status)] * 2)
    assert api._post("/chat/completions", {}) == {"ok": True}
    assert api._post_once.calls == 3
    assert api.retries_used == 2


@pytest.mark.parametrize("status", [400, 401, 404, 422])
def test_a_client_error_is_not_retried(status: int) -> None:
    """A bad key or a malformed call fails the same way however long you wait."""
    api = _retrying()
    api._post_once = _Flaky([OpenRouterError("bad request", status=status)] * 2)
    with pytest.raises(OpenRouterError):
        api._post("/chat/completions", {})
    assert api._post_once.calls == 1
    assert api.retries_used == 0


def test_retries_are_bounded_so_a_dead_provider_still_fails() -> None:
    """Patience, not persistence: the batch must die if the provider is down."""
    api = _retrying(retries=3)
    api._post_once = _Flaky([OpenRouterError("busy", status=429)] * 99)
    with pytest.raises(OpenRouterError):
        api._post("/chat/completions", {})
    assert api._post_once.calls == 4
    assert api.retries_used == 3


def test_a_200_carrying_an_upstream_error_is_retried_on_its_inner_code() -> None:
    """Rung 1 died on a 504 that arrived with a 200 status.

    The retryable code is the one inside the body, so reading only the HTTP
    status would have let that failure through as fatal.
    """
    api = _retrying()
    bodies = [
        {"error": {"message": "Provider timed out after 300354ms", "code": 504}},
        {"choices": [{"message": {"content": "hi"}}], "usage": {}},
    ]

    def post_once(path: str, payload: dict) -> dict:
        body = bodies.pop(0)
        if "error" in body and not body.get("choices"):
            detail = body["error"]
            raise OpenRouterError(json.dumps(detail), status=detail.get("code"))
        return body

    api._post_once = post_once
    assert api._post("/chat/completions", {})["choices"]
    assert api.retries_used == 1


def test_the_retry_policy_is_recorded_in_the_run_file() -> None:
    """A retried call waited through its backoff, so the arm must say so."""
    assert backend(retries=5).resolved_options["retries"] == 5


def test_a_bare_socket_timeout_is_retried_not_raised() -> None:
    """The failure a sleeping laptop produces, which the first retry missed.

    `urlopen` wraps most failures in URLError, but a timeout on the read is
    raised bare as the builtin TimeoutError, which is an OSError and not a
    URLError. On 2026-12-01 that escaped the retry and killed a rung on wake
    from sleep, having completed nothing.
    """
    from shoesearch.llm.openrouter import is_transient

    assert isinstance(TimeoutError(), OSError)
    assert is_transient(None)

    api = _retrying()
    api._post_once = _Flaky([OpenRouterError("read timed out", status=None)])
    assert api._post("/chat/completions", {}) == {"ok": True}
    assert api.retries_used == 1


def test_no_single_backoff_waits_longer_than_the_cap() -> None:
    """Patience spread over attempts, not spent on one sleep that cannot react."""
    waits: list[float] = []
    api = backend(retries=8, backoff_s=5.0, max_backoff_s=120.0, sleep=waits.append)
    api._post_once = _Flaky([OpenRouterError("busy", status=429)] * 99)
    with pytest.raises(OpenRouterError):
        api._post("/chat/completions", {})
    assert len(waits) == 8
    # Jitter is 0.5x to 1.5x, so the cap binds at 1.5x it and never above.
    assert max(waits) <= 120.0 * 1.5
    assert sum(waits) > 120.0, "eight attempts should add up to real patience"


def test_a_cloudflare_wrapper_code_is_waited_out_like_the_failure_it_wraps() -> None:
    """A 52x is Cloudflare's, not HTTP's, and it arrives wrapping a real code.

    Two ladder rungs died here on 2026-12-01: the retry had already waited out
    four 429s and 504s, and then raised on the 521/522 the provider's edge put
    around the next one. The wrapper is not in the standard transient set and
    the real failure is, so judging only the outer code throws away the answer.
    """
    body = {
        "message": "Provider returned error",
        "code": 522,
        "metadata": {
            "provider_name": "DeepInfra",
            "previous_errors": [{"code": 504, "message": "The operation was aborted"}],
        },
    }
    assert upstream_statuses(body) == (504,)
    # Either route alone is enough: the range covers it, and so does the body.
    assert is_transient(522)
    assert is_transient(522, upstream_statuses(body))
    # A wrapper code nobody has seen yet, around a failure we know.
    assert is_transient(599, upstream_statuses(body))


def test_a_body_with_no_upstream_detail_does_not_invent_one() -> None:
    assert upstream_statuses({"code": 400}) == ()
    assert upstream_statuses({"metadata": {"previous_errors": "not a list"}}) == ()
    assert upstream_statuses("a string, not an error object") == ()


def test_a_client_error_is_still_not_retried_when_nothing_wraps_it() -> None:
    assert not is_transient(400)
    assert not is_transient(401, ())


def test_reasoning_tokens_come_from_the_provider_not_from_the_total(monkeypatch) -> None:  # noqa: ANN001
    """A model thinking when told not to looks like a verbose one in a total.

    OpenRouter counts reasoning *inside* `completion_tokens`, so the two are
    indistinguishable unless `completion_tokens_details.reasoning_tokens` is
    read. `qwen3-235b-a22b-2507` does not list `reasoning` among its supported
    parameters, so the ladder's `reasoning: {enabled: false}` is dropped for
    that rung and only this field can say whether it mattered.
    """
    arm = backend()
    body = {
        "choices": [{"message": {"content": "thought about it"}}],
        "usage": {
            "prompt_tokens": 194,
            "completion_tokens": 21,
            "completion_tokens_details": {"reasoning_tokens": 7},
            "cost": 0.0012,
        },
    }
    monkeypatch.setattr(arm, "_post", lambda path, payload: body)
    response = arm.complete("hello")
    assert response.completion_tokens == 21
    assert response.reasoning_tokens == 7


def test_a_provider_that_reports_no_reasoning_detail_reads_as_zero(monkeypatch) -> None:  # noqa: ANN001
    """Absent is not the same as none, and both arrive here as 0.

    Recorded so the asymmetry is deliberate: a non-zero value is evidence that
    a model reasoned, a zero is not evidence that it did not.
    """
    for usage in (
        {"prompt_tokens": 10, "completion_tokens": 3, "cost": 0.0},
        {
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "completion_tokens_details": None,
            "cost": 0.0,
        },
    ):
        arm = backend()
        body = {"choices": [{"message": {"content": "hi"}}], "usage": usage}
        monkeypatch.setattr(arm, "_post", lambda path, payload, b=body: b)
        assert arm.complete("hello").reasoning_tokens == 0


def test_a_completion_ceiling_is_sent_and_recorded_when_asked_for() -> None:
    """The ceiling is part of what an arm ran, so it belongs in the run file.

    It does two jobs. OpenRouter reserves credit against the worst-case
    completion before a call runs, so a model advertising a 235k window is
    refused on the reservation while cheaper rungs with smaller windows are
    not -- which is what stopped the 235b rung on 2026-12-02 with $10.96 of
    key headroom unspent. And it bounds a model that does not stop.
    """
    capped = backend(max_tokens=2048)
    assert capped._payload("hello")["max_tokens"] == 2048
    assert capped.resolved_options["max_tokens"] == 2048


def test_no_ceiling_is_sent_when_none_is_asked_for() -> None:
    """The first two rungs ran uncapped and must stay reproducible as they ran."""
    plain = backend()
    assert "max_tokens" not in plain._payload("hello")
    assert "max_tokens" not in plain.resolved_options


def test_the_two_kinds_of_402_are_told_apart() -> None:
    """Both say 402 and both mention credits; only one is worth waiting out.

    `in_flight_budget_exhausted` is reservations colliding and clears on its
    own. Anything else is the account being out of money, which no amount of
    retrying fixes. On 2026-12-02 the difference cost two debugging sessions,
    because the remedy hint on both says to add credits.
    """
    from shoesearch.llm.openrouter import is_out_of_credit

    in_flight = {"code": 402, "metadata": {"reason": "in_flight_budget_exhausted"}}
    broke = {"code": 402, "metadata": {"reason": "insufficient_credits"}}
    assert not is_out_of_credit(402, in_flight)
    assert is_out_of_credit(402, broke)
    assert is_out_of_credit(402, None)
    assert not is_out_of_credit(429, broke)


def test_running_out_of_money_fails_at_once_and_says_what_to_check() -> None:
    """A balance is not a key limit, and the message must not let them blur.

    The key reported `limit 20` and `limit_remaining 10.9579` while the
    balance was about $0.002, and reading the first as the second is what
    produced two wrong diagnoses.
    """
    api = backend()
    api._post_once = _Flaky(
        [
            OpenRouterError(
                "needs more credits",
                status=402,
                detail={"code": 402, "metadata": {"reason": "insufficient_credits"}},
            )
        ]
        * 99
    )
    with pytest.raises(OpenRouterError, match="cap and not a balance"):
        api._post("/chat/completions", {})
    # Fails on the first attempt: retrying an empty account only wastes time.
    assert api._post_once.calls == 1
