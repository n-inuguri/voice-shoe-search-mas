"""The session API: one spoken turn, end to end.

Wires together everything M2 built. A turn arrives as recorded audio, goes
through STT, an architecture (V0 or V1) and TTS, and comes back as the same
``Event`` stream the eval harness consumes -- which is the point. The web UI
and the harness read one contract, so what you watch in the browser is what
the numbers are computed from.

Events are streamed as they happen rather than collected, because the
architectures are ``AsyncIterator``s and a talker-reasoner variant (V2) is
meant to speak before its results are ready. Server-sent events, not
WebSockets: the traffic is one-way once a turn starts, and SSE reconnects by
itself.

**Audio arrives as a WAV of raw PCM, deliberately.** The browser captures
float samples with an ``AudioWorklet`` and encodes a WAV in a few lines of
JavaScript. The obvious alternative, ``MediaRecorder``, produces WebM/Opus,
which would need ffmpeg or PyAV on this side to decode -- a large dependency
to carry for a local demo, and one more thing between the microphone and a
measurement. ``soundfile`` already reads WAV, and ``speech.stt.resample``
already handles the browser's 48 kHz against Whisper's 16 kHz.

    uv run --extra api --extra speech python -m shoesearch.api
"""

from __future__ import annotations

import asyncio
import io
import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Imported at module scope, not inside ``create_app``, and that is load-bearing:
# ``from __future__ import annotations`` turns every annotation into a string,
# and FastAPI resolves a handler's annotations against *module* globals. With
# ``Request`` visible only as a local, it cannot resolve the name and falls
# back to treating the parameter as a query field -- so every turn came back
# 422 "Field required" instead of reading the audio body.
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import (  # noqa: E402
    FileResponse,
    HTMLResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles  # noqa: E402

from shoesearch.agents.interface import (
    Architecture,
    Done,
    SessionState,
    ShowResults,
    Speak,
    Utterance,
)
from shoesearch.config import Config, load_config
from shoesearch.tracing import Tracer

WEB_ROOT = Path(__file__).resolve().parents[3] / "web"

#: Every architecture the UI can serve. The harness uses upper case ("V0") and
#: this uses lower; they are the same set and both are checked against it.
VARIANTS = ("v0", "v1", "v2", "v3", "v4")

#: How long a synthesised clip stays fetchable. The browser asks for it
#: immediately after the event that announces it, so this only has to outlive
#: one round trip; it exists to stop a long session growing without bound.
AUDIO_TTL_TURNS = 20


@dataclass
class Live:
    """Everything a turn needs, built once at startup rather than per request.

    Held on the app rather than rebuilt because all of it is expensive and
    all of it is warmable: the CLIP text encoder (5.9 s), the Whisper
    checkpoint, Kokoro, and the Ollama model. M2 spent a week learning that a
    load inside the first turn is indistinguishable from a slow system.
    """

    config: Config
    tools: Any
    stt: Any
    tts: Any
    router: Any
    architecture: Architecture
    tracer: Tracer
    image_root: Path
    sessions: dict[str, SessionState] = field(default_factory=dict)
    audio: dict[str, bytes] = field(default_factory=dict)
    warmed: dict[str, float] = field(default_factory=dict)

    def session(self, session_id: str) -> SessionState:
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionState(session_id=session_id)
        return self.sessions[session_id]

    def store_audio(self, wav: bytes) -> str:
        audio_id = uuid.uuid4().hex
        self.audio[audio_id] = wav
        while len(self.audio) > AUDIO_TTL_TURNS:
            self.audio.pop(next(iter(self.audio)))
        return audio_id


def _details(live: Live, item_ids: list[str]) -> dict[str, dict]:
    try:
        return live.tools.get_item_details(item_ids)
    except Exception:  # noqa: BLE001 - a missing detail must not kill the turn
        return {}


def event_payload(event: Any, live: Live) -> dict[str, Any]:
    """One architecture event as the JSON the browser receives.

    Kept here rather than on the dataclasses: the events are the shared
    contract between the harness and the UI, and giving them a serialisation
    format would bend that contract towards this particular consumer.
    """
    if isinstance(event, Speak):
        payload: dict[str, Any] = {"type": "speak", "text": event.text}
        wav = synthesise(live, event.text)
        if wav is not None:
            payload["audio"] = f"/api/audio/{live.store_audio(wav)}.wav"
        return payload

    if isinstance(event, ShowResults):
        details = _details(live, event.item_ids)
        return {
            "type": "results",
            "strategy": event.strategy,
            "items": [
                {
                    "id": hit.item_id,
                    "rank": hit.rank,
                    "score": round(float(hit.score), 4),
                    "image": f"/api/image/{hit.item_id}.jpg",
                    **{
                        key: details.get(hit.item_id, {}).get(key)
                        for key in ("brand", "sub_category", "material", "closure", "gender")
                    },
                }
                for hit in event.hits
            ],
        }

    if isinstance(event, Done):
        return {"type": "done", "reason": str(event.reason), "detail": event.detail}

    return {"type": "unknown", "repr": repr(event)}


def synthesise(live: Live, text: str) -> bytes | None:
    """Speak ``text``, or return None if TTS is unavailable.

    A failure here loses the voice and keeps the turn. The results grid is
    the part that cannot be replaced by reading the screen.
    """
    if live.tts is None or not text.strip():
        return None
    try:
        import soundfile as sf

        speech = live.tts.speak(text)
        buffer = io.BytesIO()
        sf.write(buffer, speech.audio, speech.sample_rate, format="WAV", subtype="PCM_16")
        return buffer.getvalue()
    except Exception:  # noqa: BLE001
        return None


def transcribe(live: Live, wav: bytes) -> Any:
    """Browser WAV -> transcript, resampled to whatever Whisper wants."""
    import soundfile as sf

    from shoesearch.speech.stt import resample

    audio, rate = sf.read(io.BytesIO(wav), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    wanted = live.config.speech.sample_rate
    if rate != wanted:
        audio = resample(audio, rate, wanted)
    return live.stt.transcribe(audio)


async def stream_turn(live: Live, session_id: str, wav: bytes) -> AsyncIterator[str]:
    """One turn, as server-sent events."""

    def sse(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload)}\n\n"

    session = live.session(session_id)
    try:
        transcript = await asyncio.to_thread(transcribe, live, wav)
    except Exception as error:  # noqa: BLE001
        yield sse({"type": "error", "message": f"could not transcribe: {error}"})
        return

    yield sse(
        {
            "type": "transcript",
            "text": transcript.text,
            "ms": round(transcript.latency_s * 1000),
            "audio_s": round(transcript.audio_s, 2),
        }
    )
    if transcript.is_empty:
        # VAD heard nothing. Saying so is better than searching for "".
        yield sse({"type": "error", "message": "I did not hear anything. Try again?"})
        return

    utterance = Utterance(text=transcript.text)
    try:
        async for event in live.architecture.respond(session, utterance):
            yield sse(event_payload(event, live))
    except Exception as error:  # noqa: BLE001 - one bad turn must not end the session
        yield sse({"type": "error", "message": f"{type(error).__name__}: {error}"})
        return

    yield sse({"type": "turn_end", "turn": session.turn_number, "shown": len(session.shown)})


def build_architecture(  # noqa: ANN201
    variant: str,
    tools,  # noqa: ANN001
    router,  # noqa: ANN001
    config: Config,
    tracer: Tracer | None = None,
):
    """The variant the UI serves, wired to its tools and its router.

    Split out of ``build_live`` so it can be tested without an index and a
    CLIP encoder on disk. It was untested when it was inline, and the thing
    it got wrong was invisible for exactly that reason: nothing here attached
    a rewriter, so any turn that chose ``search_rewritten`` raised in the
    browser while the identical turn worked under the harness, which does.
    """
    from shoesearch.agents.v0_pipeline import V0Pipeline, Vocabulary
    from shoesearch.agents.v1_agent import V1Agent
    from shoesearch.agents.v2_talker_reasoner import V2TalkerReasoner
    from shoesearch.agents.v3_specialist_team import V3SpecialistTeam
    from shoesearch.agents.v4_router import V4Router

    if variant == "v0":
        # ``top_k`` from the config rather than the constructor default. They
        # agree today at 10, so this fixes nothing now; it stops the browser's
        # V0 from being a differently-configured V0 the moment the config
        # moves, which is the shape of the one product bug this file produced.
        return V0Pipeline(
            tools, Vocabulary.from_catalogue(config), top_k=config.retrieval.top_k
        )
    # S2 costs a model call and it belongs to the architecture that chose it,
    # so the rewriter takes that architecture's own router (D42).
    tools.attach_rewriter(router)
    if variant == "v1":
        return V1Agent(tools, router)
    if variant == "v2":
        return V2TalkerReasoner(tools, router)
    if variant == "v3":
        return V3SpecialistTeam(tools, router)
    if variant == "v4":
        # Both branches are built through this same function, so the browser
        # routes between exactly the V0 and V1 it would otherwise serve rather
        # than near-copies of them, which is what the harness does and why
        # (D51). The classifier's vocabulary is read off the V0 branch that
        # already built it: the two cannot drift apart, and the catalogue is
        # not queried twice at startup.
        cheap = build_architecture("v0", tools, router, config, tracer)
        return V4Router(
            cheap=cheap,
            capable=build_architecture("v1", tools, router, config, tracer),
            vocabulary=cheap.vocabulary,
            tracer=tracer,
        )
    raise KeyError(f"unknown variant {variant!r}; have {sorted(VARIANTS)}")


def build_live(
    config: Config | None = None,
    variant: str = "v2",
    model_key: str = "fashion",
    warm: bool = True,
    tracer: Tracer | None = None,
) -> Live:
    """Construct everything a turn needs, and warm all of it.

    The default is V2 (D43). It is the fastest to results of the variants
    that think -- 1.52 s p50 against V1's 2.78 s, a gap that holds in the
    pre-parity runs too -- because composing the reply is off the critical
    path to the grid. It is not measurably more accurate than V1 and does
    not need to be: in a voice loop the grid arriving sooner is the product.
    """
    from shoesearch.agents.tools import CatalogueTools
    from shoesearch.llm.ollama import OllamaBackend
    from shoesearch.llm.router import ModelRouter
    from shoesearch.retrieval.embed import default_image_root
    from shoesearch.speech.stt import WhisperSTT
    from shoesearch.speech.tts import KokoroTTS
    from shoesearch.tracing import NullTracer

    config = config or load_config()
    tracer = tracer or NullTracer()
    if variant not in VARIANTS:
        # Checked before the index and the encoder load, so a typo costs a
        # message rather than six seconds and then a message.
        raise KeyError(f"unknown variant {variant!r}; have {sorted(VARIANTS)}")
    if model_key not in config.embedding.models:
        raise KeyError(f"unknown model {model_key!r}; have {sorted(config.embedding.models)}")
    tools = CatalogueTools.for_model(config, config.embedding.models[model_key], tracer=tracer)

    backend = OllamaBackend(config.llm.model, host=config.llm.host)
    talker: Any = None
    roles: dict[str, Any] = {"agent": backend}
    if variant in {"v2", "v3"}:
        # The one role that is a different, smaller model (D33). Every other
        # role shares the thinker: the comparison is between topologies, so
        # per-role model choices would confound the team with its models.
        talker = OllamaBackend(config.llm.talker_model, host=config.llm.host)
        roles["talker"] = talker
    if variant == "v2":
        roles["reasoner"] = backend
    if variant == "v3":
        roles.update(dict.fromkeys(("intent", "preference", "retrieval", "critic"), backend))
    router = ModelRouter(roles, default="agent", tracer=tracer)
    architecture = build_architecture(variant, tools, router, config, tracer)

    live = Live(
        config=config,
        tools=tools,
        stt=WhisperSTT(config, tracer=tracer),
        tts=KokoroTTS(config, tracer=tracer),
        router=router,
        architecture=architecture,
        tracer=tracer,
        image_root=default_image_root(config),
    )

    if warm:
        # Every one of these is a cold start that would otherwise land in the
        # shopper's first turn. Ollama is included because it unloads a model
        # after a few idle minutes, so "warm" is not a one-off property.
        live.warmed["encoder"] = tools.warm()
        live.warmed["stt"] = live.stt.warm()
        live.warmed["tts"] = live.tts.warm()
        if variant != "v0":
            try:
                live.warmed["llm"] = backend.warm()
            except Exception:  # noqa: BLE001 - reported by /api/health instead
                live.warmed["llm"] = -1.0
        if talker is not None:
            # A second model is a second cold start. Unwarmed, it lands in the
            # first turn as ~1 s of "slow talker" -- and the talker exists to
            # be the fast half, so that reads as the architecture failing.
            try:
                live.warmed["talker"] = talker.warm()
            except Exception:  # noqa: BLE001
                live.warmed["talker"] = -1.0
        # The LangGraph import is a cold start like any other: ~800 ms, and it
        # landed inside the first turn until it was given a name here.
        if hasattr(live.architecture, "warm"):
            live.warmed["graph"] = live.architecture.warm()
    return live


def create_app(live: Live | None = None, **kwargs: Any) -> Any:
    """The FastAPI app. ``live`` is injectable so tests need no models."""
    app = FastAPI(title="voice shoe search", docs_url="/api/docs")
    state = live if live is not None else build_live(**kwargs)
    app.state.live = state

    @app.get("/", response_class=HTMLResponse)
    async def index() -> Any:
        return FileResponse(WEB_ROOT / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        backend = state.router.backend()
        return {
            "architecture": getattr(state.architecture, "name", "?"),
            "llm": getattr(backend, "name", "?"),
            "llm_available": backend.available() if hasattr(backend, "available") else True,
            "stt": state.config.speech.stt_model,
            "tts": state.config.speech.tts_voice,
            "warmed_ms": {k: round(v * 1000) for k, v in state.warmed.items()},
            "sessions": len(state.sessions),
        }

    @app.post("/api/session")
    async def new_session() -> dict[str, str]:
        session_id = uuid.uuid4().hex[:12]
        state.session(session_id)
        return {"session_id": session_id}

    @app.post("/api/turn/{session_id}")
    async def turn(session_id: str, request: Request) -> Any:
        wav = await request.body()
        return StreamingResponse(
            stream_turn(state, session_id, wav),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/audio/{audio_id}.wav")
    async def audio(audio_id: str) -> Any:
        data = state.audio.get(audio_id)
        if data is None:
            return Response(status_code=404)
        return Response(content=data, media_type="audio/wav")

    @app.get("/api/image/{item_id}.jpg")
    async def image(item_id: str) -> Any:
        from shoesearch.retrieval.search import fetch_items

        row = fetch_items(state.config, [item_id]).get(item_id)
        if not row or not row.get("image_path"):
            return Response(status_code=404)
        path = state.image_root / str(row["image_path"])
        # The item id comes from our own index, but the path is still resolved
        # and checked: a traversal here would serve arbitrary local files.
        resolved = path.resolve()
        if not resolved.is_file() or state.image_root.resolve() not in resolved.parents:
            return Response(status_code=404)
        return FileResponse(resolved, media_type="image/jpeg")

    if WEB_ROOT.is_dir():
        app.mount("/static", StaticFiles(directory=WEB_ROOT), name="static")
    return app
