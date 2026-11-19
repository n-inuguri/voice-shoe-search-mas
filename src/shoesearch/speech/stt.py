"""Speech to text: what the shopper said.

One entry point, :class:`WhisperSTT`, behind the :class:`SpeechToText`
protocol, so the eval harness can drive a session from recorded audio and the
tests can run without 1.5 GB of weights.

Settings come from :class:`~shoesearch.config.SpeechConfig` (D21) rather than
being written here, because they were measured and will be re-measured on real
audio. The two that carry the most weight are ``device="mps"`` and
``vad_filter=True``; the config docstring says why.

**Every transcription emits a ``stt.transcribe`` span of kind MODEL.** It does
*not* go through :class:`~shoesearch.llm.router.ModelRouter`, which is a
deliberate divergence from the CLAUDE.md working rule and is recorded as D22.
The router's contract is a text prompt in and tokens out; audio has neither,
and widening it to fit would blur the one place where LLM spend is counted.
What the rule exists to protect -- nothing hidden from the trace -- is kept,
because the span is MODEL kind and so lands in ``Tracer.rollup()``'s model time
exactly as an LLM call does.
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
class Transcript:
    """What was heard, and what it cost to hear it."""

    text: str
    model: str
    #: Seconds of audio that went in.
    audio_s: float = 0.0
    #: Wall time the transcription took.
    latency_s: float = 0.0
    #: Speech segments Whisper returned. Zero means VAD found no speech.
    segments: int = 0

    @property
    def is_empty(self) -> bool:
        """No speech. The common case is the push-to-talk key released early.

        Callers must handle this rather than passing the empty string on as a
        query: an empty search is not a search, and before ``vad_filter`` this
        turn would have arrived as a confident "Thank you." instead.
        """
        return not self.text.strip()

    @property
    def realtime_factor(self) -> float:
        """Latency over audio duration. Below 1.0 is faster than real time."""
        return self.latency_s / self.audio_s if self.audio_s else 0.0


@runtime_checkable
class SpeechToText(Protocol):
    """What a turn needs in order to hear."""

    def transcribe(self, audio: np.ndarray) -> Transcript:
        """Transcribe 16 kHz mono float32 audio."""
        ...

    def warm(self) -> float:
        """Pay the model load before a shopper arrives. Returns seconds."""
        ...

    @property
    def is_warm(self) -> bool: ...


class WhisperSTT:
    """faster-whisper behind the protocol, with its cost in the trace."""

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
    def model(self) -> object:
        """The loaded checkpoint. Lazy, so constructing this class is free.

        Lazy loading is why :meth:`warm` exists: left alone, the 0.8-1.3 s load
        lands inside whichever turn happens to be first.
        """
        from faster_whisper import WhisperModel

        return WhisperModel(
            self.speech.stt_model,
            device=self.speech.stt_device,
            compute_type=self.speech.stt_compute_type,
        )

    @property
    def is_warm(self) -> bool:
        """True once the checkpoint is loaded.

        Reads the ``cached_property`` cache rather than touching ``self.model``,
        which would load 1.5 GB to answer a question about whether 1.5 GB had
        been loaded.
        """
        return "model" in self.__dict__

    def warm(self) -> float:
        """Load the checkpoint and run one throwaway transcription.

        Two costs, as with the CLIP encoder: constructing the model, then the
        first forward pass. Unlike the encoder this needs only **one** shape,
        not one per input size, because Whisper's encoder always consumes a
        fixed 30-second mel window -- measured at 426 ms for 1 s of audio and
        442 ms for 25 s. So a single warm-up covers every utterance length a
        shopper can produce.

        The throwaway pass deliberately runs with ``vad_filter=False`` and
        audible noise. Warming on silence with VAD on would short-circuit
        before the encoder ran and leave the real cost unpaid, while reporting
        success.
        """
        with self.tracer.span(
            "stt.warm",
            SpanKind.INTERNAL,
            **{"stt.model": self.speech.stt_model, "stt.was_warm": self.is_warm},
        ) as span:
            started = time.perf_counter()
            rng = np.random.default_rng(self.config.seed)
            noise = rng.normal(0, 0.05, self.speech.sample_rate // 2).astype(np.float32)
            self._run(noise, vad_filter=False)
            elapsed = time.perf_counter() - started
            span.set(**{"stt.warm_s": elapsed, "stt.device": self.speech.stt_device})
            return elapsed

    def transcribe(self, audio: np.ndarray) -> Transcript:
        audio = _as_mono_float32(audio)
        audio_s = len(audio) / self.speech.sample_rate
        with self.tracer.span(
            "stt.transcribe",
            SpanKind.MODEL,
            **{
                "gen_ai.operation.name": "transcribe",
                "gen_ai.request.model": self.speech.stt_model,
                "stt.audio_s": audio_s,
                "stt.device": self.speech.stt_device,
            },
        ) as span:
            started = time.perf_counter()
            text, segments = self._run(audio, vad_filter=self.speech.stt_vad_filter)
            transcript = Transcript(
                text=text.strip(),
                model=self.speech.stt_model,
                audio_s=audio_s,
                latency_s=time.perf_counter() - started,
                segments=segments,
            )
            span.set(
                **{
                    "stt.segments": transcript.segments,
                    "stt.empty": transcript.is_empty,
                    "stt.chars": len(transcript.text),
                }
            )
            return transcript

    def _run(self, audio: np.ndarray, *, vad_filter: bool) -> tuple[str, int]:
        """Transcribe and drain the generator.

        ``WhisperModel.transcribe`` returns a *generator* and does almost no
        work until it is consumed, so anything timing it has to collect the
        segments here rather than return them lazily to a caller who may time
        something else.
        """
        segments, _info = self.model.transcribe(  # type: ignore[attr-defined]
            audio,
            language=self.speech.stt_language,
            beam_size=self.speech.stt_beam_size,
            vad_filter=vad_filter,
        )
        collected = list(segments)
        return "".join(segment.text for segment in collected), len(collected)


class FakeSTT:
    """A deterministic stand-in, so sessions can be tested without weights.

    Mirrors :class:`~shoesearch.llm.router.FakeLLM`: give it ``transcripts`` to
    replay in order. It still emits the same spans, so a traced test exercises
    the real span shape.
    """

    def __init__(
        self,
        transcripts: list[str] | None = None,
        model: str = "fake-stt",
        tracer: Tracer | None = None,
        sample_rate: int = 16_000,
    ) -> None:
        self._transcripts = list(transcripts or [])
        self._index = 0
        self.model_name = model
        self.sample_rate = sample_rate
        self.tracer: Tracer = tracer or NullTracer()
        self.heard: list[float] = []
        self._warm = False

    @property
    def is_warm(self) -> bool:
        return self._warm

    def warm(self) -> float:
        with self.tracer.span(
            "stt.warm", SpanKind.INTERNAL, **{"stt.model": self.model_name}
        ) as span:
            self._warm = True
            span.set(**{"stt.warm_s": 0.0})
            return 0.0

    def transcribe(self, audio: np.ndarray) -> Transcript:
        audio = _as_mono_float32(audio)
        audio_s = len(audio) / self.sample_rate
        self.heard.append(audio_s)
        with self.tracer.span(
            "stt.transcribe",
            SpanKind.MODEL,
            **{
                "gen_ai.operation.name": "transcribe",
                "gen_ai.request.model": self.model_name,
                "stt.audio_s": audio_s,
            },
        ) as span:
            if self._transcripts:
                text = self._transcripts[min(self._index, len(self._transcripts) - 1)]
                self._index += 1
            else:
                text = ""
            transcript = Transcript(
                text=text, model=self.model_name, audio_s=audio_s, segments=1 if text else 0
            )
            span.set(**{"stt.segments": transcript.segments, "stt.empty": transcript.is_empty})
            return transcript


def _as_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Coerce to the one shape everything downstream assumes.

    A microphone hands back ``(frames, channels)``; a file may arrive as int16.
    Normalising once here means neither the model nor the tests has to care,
    and an int16 array passed straight to Whisper would be silently treated as
    enormous float amplitudes rather than failing.
    """
    audio = np.asarray(audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    return np.ascontiguousarray(audio, dtype=np.float32)


def load_wav(path: Path | str, target_rate: int = 16_000) -> np.ndarray:
    """Read a WAV file as 16 kHz mono float32, resampling if it has to."""
    import soundfile as sf

    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    audio = _as_mono_float32(audio)
    if rate != target_rate:
        audio = resample(audio, rate, target_rate)
    return audio


def resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Rate-convert with a polyphase filter.

    Kokoro speaks at 24 kHz and Whisper listens at 16 kHz, so something has to
    do this; doing it in one named place keeps it out of any timed section.
    """
    if source_rate == target_rate:
        return _as_mono_float32(audio)
    from math import gcd

    from scipy.signal import resample_poly

    divisor = gcd(source_rate, target_rate)
    converted = resample_poly(audio, target_rate // divisor, source_rate // divisor)
    return _as_mono_float32(converted)
