"""Text to speech: what the assistant says back.

Kokoro-82M, chosen over Piper because its weights *and* its code are
Apache-2.0, against a GPL-3.0 engine with per-voice licences whose MIT
predecessor was archived in October 2025. The full comparison, including the
GPL phonemizer that arrives with Kokoro regardless, is in ``docs/licenses.md``.

As with :mod:`shoesearch.speech.stt`, synthesis emits a MODEL-kind span and
does not pass through the model router (D22).

**Latency here is not the same shape as STT.** Whisper pays a fixed cost for a
fixed 30-second window; Kokoro's cost scales with how much there is to say.
That makes the *length of the assistant's reply* a latency decision, which is
worth knowing before a variant is written that explains itself at length.
:attr:`Speech.realtime_factor` is what makes that visible per call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from shoesearch.config import Config, SpeechConfig
from shoesearch.tracing import NullTracer, SpanKind, Tracer


@dataclass(frozen=True)
class Speech:
    """Synthesised audio, and what it cost.

    Named ``Speech`` rather than ``Utterance`` on purpose: ``Utterance`` is
    already the shopper's turn in ``agents.interface``, and two different
    meanings behind one name is how a trace stops being readable.
    """

    audio: np.ndarray
    sample_rate: int
    model: str
    text: str = ""
    latency_s: float = 0.0

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sample_rate if self.sample_rate else 0.0

    @property
    def realtime_factor(self) -> float:
        """Synthesis time over audio produced. Below 1.0 is faster than speech.

        The number that says whether the assistant can start talking before it
        has finished thinking.
        """
        return self.latency_s / self.duration_s if self.duration_s else 0.0

    def save(self, path: Path | str) -> Path:
        import soundfile as sf

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(destination), self.audio, self.sample_rate)
        return destination


@runtime_checkable
class TextToSpeech(Protocol):
    """What a turn needs in order to answer out loud."""

    def speak(self, text: str) -> Speech: ...

    def warm(self) -> float: ...

    @property
    def is_warm(self) -> bool: ...


class KokoroTTS:
    """Kokoro behind the protocol, with its cost in the trace."""

    def __init__(
        self,
        config: Config | None = None,
        speech: SpeechConfig | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.config = config or Config()
        self.speech = speech or self.config.speech
        self.tracer: Tracer = tracer or NullTracer()

    @cached_property
    def pipeline(self) -> object:
        from kokoro import KPipeline

        return KPipeline(lang_code=self.speech.tts_lang_code)

    @property
    def is_warm(self) -> bool:
        return "pipeline" in self.__dict__

    def warm(self) -> float:
        """Build the pipeline and synthesise one throwaway phrase.

        Measured on this machine: the first call takes ~2.3 s and the second
        ~0.18 s, so this is the same two-part cost the CLIP encoder and the
        Whisper checkpoint both have. Three models now need warming at startup,
        which is the argument for :func:`shoesearch.speech.warm_all` rather
        than three remembered calls.
        """
        with self.tracer.span(
            "tts.warm",
            SpanKind.INTERNAL,
            **{"tts.voice": self.speech.tts_voice, "tts.was_warm": self.is_warm},
        ) as span:
            started = time.perf_counter()
            self._synthesise(self.speech.warm_text)
            elapsed = time.perf_counter() - started
            span.set(**{"tts.warm_s": elapsed})
            return elapsed

    def speak(self, text: str) -> Speech:
        with self.tracer.span(
            "tts.speak",
            SpanKind.MODEL,
            **{
                "gen_ai.operation.name": "synthesize",
                "gen_ai.request.model": "kokoro-82m",
                "tts.voice": self.speech.tts_voice,
                "tts.chars": len(text),
            },
        ) as span:
            started = time.perf_counter()
            audio = self._synthesise(text)
            result = Speech(
                audio=audio,
                sample_rate=self.speech.tts_sample_rate,
                model="kokoro-82m",
                text=text,
                latency_s=time.perf_counter() - started,
            )
            span.set(
                **{
                    "tts.audio_s": result.duration_s,
                    "tts.realtime_factor": result.realtime_factor,
                }
            )
            return result

    def _synthesise(self, text: str) -> np.ndarray:
        chunks = [
            chunk.audio.numpy()
            for chunk in self.pipeline(  # type: ignore[operator]
                text, voice=self.speech.tts_voice, speed=self.speech.tts_speed
            )
        ]
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32)


class FakeTTS:
    """Silence of a plausible length, so tests need no 327 MB checkpoint.

    Length is derived from the text at a fixed speaking rate, so a test can
    still assert that a longer reply takes longer to say -- which is the
    property that matters for latency.
    """

    #: Roughly conversational, and only used to shape the stand-in audio.
    CHARS_PER_SECOND = 15.0

    def __init__(
        self,
        sample_rate: int = 24_000,
        tracer: Tracer | None = None,
        model: str = "fake-tts",
    ) -> None:
        self.sample_rate = sample_rate
        self.tracer: Tracer = tracer or NullTracer()
        self.model_name = model
        self.spoken: list[str] = []
        self._warm = False

    @property
    def is_warm(self) -> bool:
        return self._warm

    def warm(self) -> float:
        with self.tracer.span("tts.warm", SpanKind.INTERNAL, **{"tts.voice": "fake"}) as span:
            self._warm = True
            span.set(**{"tts.warm_s": 0.0})
            return 0.0

    def speak(self, text: str) -> Speech:
        self.spoken.append(text)
        with self.tracer.span(
            "tts.speak",
            SpanKind.MODEL,
            **{
                "gen_ai.operation.name": "synthesize",
                "gen_ai.request.model": self.model_name,
                "tts.chars": len(text),
            },
        ) as span:
            frames = int(max(len(text), 1) / self.CHARS_PER_SECOND * self.sample_rate)
            result = Speech(
                audio=np.zeros(frames, dtype=np.float32),
                sample_rate=self.sample_rate,
                model=self.model_name,
                text=text,
            )
            span.set(**{"tts.audio_s": result.duration_s})
            return result
