"""The session API, exercised without a single model.

``Live`` is injectable for exactly this reason: the same pattern as the
speech protocols. A turn here runs real routing, real event serialisation and
the real SSE framing, with fakes standing in for Whisper, Kokoro and the
catalogue -- so the suite still needs no weights, no audio device and no
Ollama, and still fails if the wiring breaks.
"""

from __future__ import annotations

import io
import json
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi", reason="needs the 'api' extra")
from fastapi.testclient import TestClient  # noqa: E402

from shoesearch.agents.interface import (  # noqa: E402
    Done,
    DoneReason,
    SessionState,
    ShowResults,
    Speak,
    Utterance,
)
from shoesearch.api.app import Live, create_app, event_payload  # noqa: E402
from shoesearch.config import Config  # noqa: E402
from shoesearch.retrieval.search import SearchHit  # noqa: E402
from shoesearch.tracing import NullTracer  # noqa: E402

RATE = 16_000


def wav_bytes(seconds: float = 1.0, rate: int = RATE, amplitude: float = 0.1) -> bytes:
    """A WAV of noise, shaped like what the browser's worklet encodes."""
    rng = np.random.default_rng(17)
    samples = (rng.normal(0, amplitude, int(seconds * rate)) * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
    return buffer.getvalue()


@dataclass
class FakeTranscript:
    text: str
    audio_s: float = 1.0
    latency_s: float = 0.123
    segments: int = 1

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


class FakeSTT:
    def __init__(self, text: str = "black leather ankle boots") -> None:
        self.text = text
        self.heard: list[int] = []

    def transcribe(self, audio: np.ndarray) -> FakeTranscript:
        self.heard.append(len(audio))
        return FakeTranscript(self.text)


class FakeTools:
    def get_item_details(self, item_ids) -> dict[str, dict]:  # noqa: ANN001
        return {
            i: {"brand": "Frye", "sub_category": "Ankle", "material": "Leather"} for i in item_ids
        }


class ScriptedArchitecture:
    name = "scripted"

    def __init__(self, events) -> None:  # noqa: ANN001
        self.events = events
        self.seen: list[str] = []

    async def respond(self, session: SessionState, utterance: Utterance):  # noqa: ANN201
        self.seen.append(utterance.text)
        session.record_turn(utterance)
        for event in self.events:
            yield event


def hits(count: int = 2) -> list[SearchHit]:
    return [SearchHit(item_id=f"item-{i}", score=1.0 - i / 10, rank=i + 1) for i in range(count)]


def make_live(events=None, stt: FakeSTT | None = None, **kwargs) -> Live:  # noqa: ANN001
    return Live(
        config=Config(),
        tools=FakeTools(),
        stt=stt or FakeSTT(),
        tts=None,  # no Kokoro: a speak event simply carries no audio url
        router=None,
        architecture=ScriptedArchitecture(
            events if events is not None else [Speak("Here are two."), ShowResults(hits(), "s1")]
        ),
        tracer=NullTracer(),
        image_root=Path("/nonexistent"),
        **kwargs,
    )


def read_sse(body: str) -> list[dict]:
    return [
        json.loads(line[6:])
        for frame in body.split("\n\n")
        for line in frame.split("\n")
        if line.startswith("data: ")
    ]


# --- serialisation ----------------------------------------------------------


def test_results_carry_what_a_grid_needs() -> None:
    payload = event_payload(ShowResults(hits(2), "v1_search_text"), make_live())
    assert payload["type"] == "results"
    assert payload["strategy"] == "v1_search_text"
    first = payload["items"][0]
    assert first["rank"] == 1
    assert first["image"] == "/api/image/item-0.jpg"
    assert first["brand"] == "Frye"


def test_a_speak_event_without_tts_still_arrives() -> None:
    """Losing the voice must not lose the turn."""
    payload = event_payload(Speak("hello"), make_live())
    assert payload == {"type": "speak", "text": "hello"}


def test_done_keeps_its_reason() -> None:
    payload = event_payload(Done(DoneReason.SATISFIED), make_live())
    assert payload["type"] == "done"
    assert payload["reason"] == "satisfied"


# --- a turn -----------------------------------------------------------------


def test_a_turn_streams_transcript_then_events() -> None:
    live = make_live()
    client = TestClient(create_app(live))
    session_id = client.post("/api/session").json()["session_id"]

    response = client.post(f"/api/turn/{session_id}", content=wav_bytes())
    assert response.status_code == 200
    events = read_sse(response.text)

    assert [e["type"] for e in events] == ["transcript", "speak", "results", "turn_end"]
    assert events[0]["text"] == "black leather ankle boots"
    assert live.architecture.seen == ["black leather ankle boots"]


def test_audio_is_resampled_to_what_whisper_wants() -> None:
    """The browser records at its own rate, usually 48 kHz, and says so in the WAV."""
    stt = FakeSTT()
    live = make_live(stt=stt)
    client = TestClient(create_app(live))
    session_id = client.post("/api/session").json()["session_id"]

    client.post(f"/api/turn/{session_id}", content=wav_bytes(seconds=1.0, rate=48_000))
    assert stt.heard == [pytest.approx(Config().speech.sample_rate, rel=0.02)]


def test_silence_is_reported_rather_than_searched() -> None:
    """An empty transcript must never become an empty query."""
    live = make_live(stt=FakeSTT(text="   "))
    client = TestClient(create_app(live))
    session_id = client.post("/api/session").json()["session_id"]

    events = read_sse(client.post(f"/api/turn/{session_id}", content=wav_bytes()).text)
    assert [e["type"] for e in events] == ["transcript", "error"]
    assert live.architecture.seen == []


def test_a_failing_turn_does_not_end_the_session() -> None:
    class Exploding(ScriptedArchitecture):
        async def respond(self, session, utterance):  # noqa: ANN001, ANN201
            session.record_turn(utterance)
            raise RuntimeError("the model fell over")
            yield  # pragma: no cover - makes this an async generator

    live = make_live()
    live.architecture = Exploding([])
    client = TestClient(create_app(live))
    session_id = client.post("/api/session").json()["session_id"]

    events = read_sse(client.post(f"/api/turn/{session_id}", content=wav_bytes()).text)
    assert events[-1]["type"] == "error"
    assert "the model fell over" in events[-1]["message"]
    # Still usable afterwards.
    assert client.post(f"/api/turn/{session_id}", content=wav_bytes()).status_code == 200


def test_state_persists_across_turns_in_one_session() -> None:
    live = make_live()
    client = TestClient(create_app(live))
    session_id = client.post("/api/session").json()["session_id"]

    for _ in range(3):
        client.post(f"/api/turn/{session_id}", content=wav_bytes())
    assert live.session(session_id).turn_number == 3
    assert len(live.sessions) == 1


def test_sessions_do_not_leak_into_each_other() -> None:
    live = make_live()
    client = TestClient(create_app(live))
    first = client.post("/api/session").json()["session_id"]
    second = client.post("/api/session").json()["session_id"]

    client.post(f"/api/turn/{first}", content=wav_bytes())
    assert live.session(first).turn_number == 1
    assert live.session(second).turn_number == 0


# --- the bits that serve files ---------------------------------------------


def test_a_missing_image_is_a_404_not_a_crash() -> None:
    client = TestClient(create_app(make_live()))
    assert client.get("/api/image/not-a-real-item.jpg").status_code == 404


def test_stored_audio_is_evicted_rather_than_growing_without_bound() -> None:
    from shoesearch.api.app import AUDIO_TTL_TURNS

    live = make_live()
    ids = [live.store_audio(b"wav") for _ in range(AUDIO_TTL_TURNS + 5)]
    assert len(live.audio) == AUDIO_TTL_TURNS
    assert ids[-1] in live.audio
    assert ids[0] not in live.audio


def test_every_thinking_variant_gets_a_rewriter_wired() -> None:
    """S2 raises rather than silently doing S1 when no rewriter is attached,
    which is the right design and made this a 500 instead of a wrong answer.

    The harness attached one and the API did not, so a turn that chose
    ``search_rewritten`` died in the browser while the identical turn passed
    under eval -- the measurement and the product disagreeing about what the
    system is. V0 is excluded because it has no tools and no model call.
    """
    from shoesearch.api.app import VARIANTS, build_architecture
    from shoesearch.config import Config

    class RecordingTools:
        def __init__(self) -> None:
            self.routers: list[object] = []

        def attach_rewriter(self, router, role: str = "retrieval") -> None:  # noqa: ANN001
            self.routers.append(router)

    for variant in VARIANTS:
        if variant == "v0":
            continue
        tools = RecordingTools()
        router = object()
        build_architecture(variant, tools, router, Config())
        assert tools.routers == [router], f"{variant} never wired a rewriter"


def test_the_ui_defaults_to_the_variant_that_reaches_results_first() -> None:
    """D43: V2 is the latency candidate -- 1.52 s to results against V1's
    2.78 s p50, because composing the reply is off the critical path."""
    import inspect

    from shoesearch.api.app import build_live

    assert inspect.signature(build_live).parameters["variant"].default == "v2"


def test_an_unknown_variant_fails_before_anything_expensive_loads() -> None:
    """``build_live`` loads an index and a CLIP encoder, about six seconds of
    work. A typo in the variant should cost a message, not six seconds and
    then a message -- and the check also keeps the UI's variant list and the
    architectures it can actually construct from drifting apart."""
    from shoesearch.api.app import VARIANTS, build_live

    with pytest.raises(KeyError, match="unknown variant"):
        build_live(variant="v9", warm=False)

    assert VARIANTS == ("v0", "v1", "v2", "v3")
