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


def test_a_missing_image_is_a_404_not_a_crash(catalogue) -> None:  # noqa: ANN001, ARG001
    client = TestClient(create_app(make_live()))
    assert client.get("/api/image/not-a-real-item.jpg").status_code == 404


def test_stored_audio_is_evicted_rather_than_growing_without_bound() -> None:
    from shoesearch.api.app import AUDIO_TTL_TURNS

    live = make_live()
    ids = [live.store_audio(b"wav") for _ in range(AUDIO_TTL_TURNS + 5)]
    assert len(live.audio) == AUDIO_TTL_TURNS
    assert ids[-1] in live.audio
    assert ids[0] not in live.audio


class RecordingTools:
    """Stands in for ``CatalogueTools``, recording only what gets wired to it."""

    def __init__(self) -> None:
        self.routers: list[object] = []

    def attach_rewriter(self, router, role: str = "retrieval") -> None:  # noqa: ANN001
        self.routers.append(router)


@pytest.fixture
def no_catalogue(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the V0-shaped variants build without an ingested catalogue on disk.

    ``Vocabulary.from_catalogue`` is the only thing in ``build_architecture``
    that touches the database, and this suite's whole point is that the API
    wiring is testable without weights, audio or data.
    """
    from shoesearch.agents.v0_pipeline import Vocabulary

    vocabulary = Vocabulary.from_values(categories=("Shoes",), materials=("Leather",))
    monkeypatch.setattr(
        Vocabulary, "from_catalogue", classmethod(lambda cls, config: vocabulary)  # noqa: ARG005
    )


def test_every_thinking_variant_gets_a_rewriter_wired(no_catalogue: None) -> None:
    """S2 raises rather than silently doing S1 when no rewriter is attached,
    which is the right design and made this a 500 instead of a wrong answer.

    The harness attached one and the API did not, so a turn that chose
    ``search_rewritten`` died in the browser while the identical turn passed
    under eval -- the measurement and the product disagreeing about what the
    system is. V0 is excluded because it has no tools and no model call.

    V4 wires the rewriter more than once, because it builds its own V1 branch
    through this same function and that branch wires one too. Asserted as
    "every wiring used this architecture's router" rather than "exactly one
    wiring", since the second is a fact about the call graph and the first is
    the property D42 actually asks for.
    """
    from shoesearch.api.app import VARIANTS, build_architecture
    from shoesearch.config import Config

    for variant in VARIANTS:
        if variant == "v0":
            continue
        tools = RecordingTools()
        router = object()
        build_architecture(variant, tools, router, Config())
        assert tools.routers, f"{variant} never wired a rewriter"
        assert all(r is router for r in tools.routers), f"{variant} wired a foreign router"


def test_v4_is_reachable_from_the_browser(no_catalogue: None) -> None:
    """V4 is the one architecture in this study that beat what it replaced,
    and for a milestone it was the only one the UI could not serve: it existed
    in the harness, in the report and in the blog, and not in the product."""
    from shoesearch.agents.v0_pipeline import V0Pipeline
    from shoesearch.agents.v1_agent import V1Agent
    from shoesearch.agents.v4_router import V4Router
    from shoesearch.api.app import build_architecture
    from shoesearch.config import Config

    built = build_architecture("v4", RecordingTools(), object(), Config())

    assert isinstance(built, V4Router)
    assert isinstance(built.cheap, V0Pipeline)
    assert isinstance(built.capable, V1Agent)


def test_v4s_classifier_reads_the_vocabulary_its_own_v0_branch_uses(
    no_catalogue: None,
) -> None:
    """The router decides by parsing the turn with V0's vocabulary, so a
    classifier holding a *different* vocabulary from the branch it routes to
    would send turns to a V0 that disagrees about what they said. Identity,
    not equality: two equal vocabularies built separately would still drift
    the moment one of the two construction paths changed."""
    from shoesearch.api.app import build_architecture
    from shoesearch.config import Config

    built = build_architecture("v4", RecordingTools(), object(), Config())

    assert built.vocabulary is built.cheap.vocabulary


def test_the_browsers_v0_uses_the_configured_top_k(no_catalogue: None) -> None:
    """``V0Pipeline`` defaults ``top_k`` to 10 and the config also says 10, so
    this asserts nothing today. It asserts that they stay the same number: a
    browser V0 silently retrieving a different depth from the measured V0 is
    the exact shape of the one product bug this file has produced."""
    from shoesearch.api.app import build_architecture
    from shoesearch.config import Config

    config = Config()
    for variant in ("v0", "v4"):
        built = build_architecture(variant, RecordingTools(), object(), config)
        pipeline = built if variant == "v0" else built.cheap
        assert pipeline.top_k == config.retrieval.top_k


def test_the_server_offers_every_variant_the_app_can_build(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """These were two hand-written lists and they disagreed. V4 was in the
    app's and absent from the CLI's, which is a variant you can construct and
    cannot ask for.

    Read off the parser's own rejection message rather than by starting the
    server once per variant, which would want a catalogue, an encoder and
    Ollama to say something this file can establish for free.
    """
    from shoesearch.api.__main__ import main
    from shoesearch.api.app import VARIANTS

    with pytest.raises(SystemExit) as raised:
        main(["--variant", "v9"])
    assert raised.value.code == 2

    offered = capsys.readouterr().err
    assert "invalid choice: 'v9'" in offered
    for variant in VARIANTS:
        assert variant in offered, f"{variant} is not offered by the server"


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

    assert VARIANTS == ("v0", "v1", "v2", "v3", "v4")
