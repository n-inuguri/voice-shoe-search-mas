"""Speech in and speech out, without weights, a microphone, or a network.

Every test here runs on stand-ins or on a stubbed ``WhisperModel``. That is a
hard requirement, not a convenience: the suite is the regression check on every
commit, and a suite that needed 1.8 GB of checkpoints and an audio device would
stop being run.

What is deliberately *not* tested here is whether Whisper hears correctly.
That is a measurement, it lives in ``experiments/whisper_model_choice.py``, and
it needs real audio. These tests cover the contract around the model: that the
cost lands in the trace, that warming moves it out of the turn, that silence is
handled rather than hallucinated onwards, and that audio arrives in the one
shape everything downstream assumes.
"""

from __future__ import annotations

import numpy as np
import pytest

from shoesearch.config import Config, SpeechConfig
from shoesearch.speech import FakeSTT, FakeTTS, Speech, Transcript, warm_all
from shoesearch.speech.capture import SILENCE_RMS, Recording
from shoesearch.speech.stt import SpeechToText, WhisperSTT, _as_mono_float32, resample
from shoesearch.speech.tts import TextToSpeech
from shoesearch.tracing import SpanKind, Tracer

RATE = 16_000


# --- stubs ------------------------------------------------------------------


class StubSegment:
    def __init__(self, text: str) -> None:
        self.text = text


class StubWhisperModel:
    """Stands in for faster-whisper's ``WhisperModel``.

    Returns a **generator**, as the real one does, so a caller that forgets to
    drain it fails here the way it would in production rather than silently
    measuring nothing.
    """

    def __init__(self, text: str = " in leather") -> None:
        self.text = text
        self.calls: list[dict] = []

    def transcribe(self, audio, **options):  # noqa: ANN001, ANN202
        self.calls.append({"samples": len(audio), "dtype": audio.dtype, **options})
        segments = [StubSegment(self.text)] if self.text else []
        return (segment for segment in segments), {"language": "en"}


def make_stt(tracer: Tracer | None = None, text: str = " in leather") -> tuple:
    stt = WhisperSTT(Config(), tracer=tracer)
    stub = StubWhisperModel(text)
    stt.__dict__["model"] = stub  # pre-empt the real checkpoint loader
    return stt, stub


def speech_like(seconds: float = 1.0, amplitude: float = 0.1) -> np.ndarray:
    rng = np.random.default_rng(17)
    return rng.normal(0, amplitude, int(seconds * RATE)).astype(np.float32)


# --- the protocols are actually satisfied -----------------------------------


def test_the_fakes_satisfy_the_protocols() -> None:
    """If a fake drifts from its protocol, every test using it tests nothing."""
    assert isinstance(FakeSTT(), SpeechToText)
    assert isinstance(FakeTTS(), TextToSpeech)


def test_whisper_stt_satisfies_the_protocol() -> None:
    assert isinstance(WhisperSTT(Config()), SpeechToText)


# --- audio arrives in one shape ---------------------------------------------


def test_stereo_is_mixed_to_mono() -> None:
    stereo = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    mono = _as_mono_float32(stereo)
    assert mono.shape == (3,)
    assert mono.tolist() == pytest.approx([0.5, 0.5, 1.0])


def test_int16_is_scaled_not_reinterpreted() -> None:
    """A WAV read as int16 must become [-1, 1] floats.

    Passed through unscaled it would reach the model as amplitudes in the
    thousands. Whisper would not raise; it would just transcribe badly, which
    is the kind of bug that gets blamed on the model.
    """
    loud = np.array([32767, -32768, 0], dtype=np.int16)
    converted = _as_mono_float32(loud)
    assert converted.dtype == np.float32
    assert converted.max() <= 1.0
    assert converted.min() >= -1.0


def test_resampling_changes_length_by_the_rate_ratio() -> None:
    """Kokoro speaks at 24 kHz, Whisper listens at 16 kHz."""
    at_24k = speech_like(1.0)
    at_16k = resample(at_24k, 24_000, 16_000)
    assert len(at_16k) == pytest.approx(len(at_24k) * 2 / 3, rel=0.01)
    assert at_16k.dtype == np.float32


def test_resampling_to_the_same_rate_is_a_no_op() -> None:
    audio = speech_like(0.1)
    assert np.array_equal(resample(audio, RATE, RATE), audio)


# --- transcription puts its cost in the trace -------------------------------


def test_transcription_emits_a_model_span() -> None:
    """STT does not go through the model router (D22), so the span is the only
    thing keeping it out of the trace's blind spot."""
    tracer = Tracer()
    stt, _ = make_stt(tracer)
    stt.transcribe(speech_like(2.0))

    span = next(s for s in tracer.spans if s.name == "stt.transcribe")
    assert span.kind is SpanKind.MODEL
    # Against the configured checkpoint, not a literal: which checkpoint wins
    # is a decision that has already changed once (D21 -> D23), and a test that
    # pins the name would fail on the change without saying anything about the
    # span, which is what this is actually guarding.
    assert span.attributes["gen_ai.request.model"] == Config().speech.stt_model
    assert span.attributes["stt.audio_s"] == pytest.approx(2.0)


def test_stt_time_counts_as_model_time_in_the_rollup() -> None:
    """The point of the MODEL kind: ``rollup()`` must see STT as model time.

    If it were INTERNAL, speech would land in ``overhead_s`` and be reported as
    orchestration cost, which would overstate exactly the number the
    architecture comparison is about.
    """
    tracer = Tracer()
    stt, _ = make_stt(tracer)
    with tracer.span("turn", SpanKind.TURN):
        stt.transcribe(speech_like(1.0))
    assert tracer.rollup()["model_calls"] == 1


def test_the_transcript_carries_what_it_cost() -> None:
    stt, _ = make_stt()
    transcript = stt.transcribe(speech_like(2.0))
    assert transcript.text == "in leather"
    assert transcript.audio_s == pytest.approx(2.0)
    assert transcript.latency_s >= 0.0
    assert transcript.segments == 1


def test_settings_reach_the_model_rather_than_being_decorative() -> None:
    """The checkpoint decision is config, so the config must reach the call.

    Asserted against ``SpeechConfig`` rather than against literals: the
    measured values have already changed twice (D21 -> D23 -> D24) and a test
    that pins them fails on the decision instead of on the wiring it exists to
    guard.

    ``vad_filter`` is the exception and *is* pinned to True. It is not a tuning
    knob: with it off, silence transcribes as "Thank you." -- and, as the
    checkpoint spike found the hard way, measuring with it off compares a
    configuration the system never runs.
    """
    speech = Config().speech
    stt, stub = make_stt()
    stt.transcribe(speech_like(1.0))
    assert stub.calls[0]["vad_filter"] is True
    assert speech.stt_vad_filter is True
    assert stub.calls[0]["beam_size"] == speech.stt_beam_size
    assert stub.calls[0]["language"] == speech.stt_language


def test_a_different_config_is_honoured() -> None:
    config = Config(speech=SpeechConfig(stt_beam_size=5, stt_vad_filter=False))
    stt = WhisperSTT(config)
    stub = StubWhisperModel()
    stt.__dict__["model"] = stub
    stt.transcribe(speech_like(1.0))
    assert stub.calls[0]["beam_size"] == 5
    assert stub.calls[0]["vad_filter"] is False


# --- silence ----------------------------------------------------------------


def test_silence_yields_an_empty_transcript_not_an_invented_one() -> None:
    """VAD returning no segments must surface as ``is_empty``.

    The measured failure without it: two seconds of silence transcribes to
    "Thank you." and goes on to be used as a search query.
    """
    stt, _ = make_stt(text="")
    transcript = stt.transcribe(np.zeros(RATE, dtype=np.float32))
    assert transcript.is_empty
    assert transcript.segments == 0


def test_whitespace_only_counts_as_empty() -> None:
    assert Transcript(text="   ", model="x").is_empty


def test_the_empty_flag_reaches_the_span() -> None:
    tracer = Tracer()
    stt, _ = make_stt(tracer, text="")
    stt.transcribe(np.zeros(RATE, dtype=np.float32))
    span = next(s for s in tracer.spans if s.name == "stt.transcribe")
    assert span.attributes["stt.empty"] is True


# --- warming ----------------------------------------------------------------


def test_a_fresh_stt_is_cold_and_asking_does_not_load_it() -> None:
    stt = WhisperSTT(Config())
    for _ in range(3):
        assert stt.is_warm is False
    assert "model" not in stt.__dict__


def test_warming_runs_a_forward_pass_not_just_a_load() -> None:
    """Constructing the model is not enough: the first forward pass costs too.

    And it must not warm on silence with VAD on, which would short-circuit
    before the encoder and report success without paying the cost.
    """
    stt, stub = make_stt()
    stt.warm()
    assert len(stub.calls) == 1
    assert stub.calls[0]["vad_filter"] is False
    assert stub.calls[0]["samples"] > 0


def test_warming_emits_an_internal_span_outside_any_turn() -> None:
    tracer = Tracer()
    stt, _ = make_stt(tracer)
    stt.warm()
    span = next(s for s in tracer.spans if s.name == "stt.warm")
    assert span.kind is SpanKind.INTERNAL
    assert span.parent_id is None
    assert "stt.warm_s" in span.attributes


def test_a_transcription_after_warming_does_not_contain_the_load() -> None:
    """The regression this exists to prevent, mirroring the encoder's test."""
    tracer = Tracer()
    stt, _ = make_stt(tracer)
    stt.warm()
    stt.transcribe(speech_like(1.0))
    warm = next(s for s in tracer.spans if s.name == "stt.warm")
    transcribe = next(s for s in tracer.spans if s.name == "stt.transcribe")
    assert warm.end_time <= transcribe.start_time


def test_warm_all_reports_every_model_it_warmed() -> None:
    stt, tts = FakeSTT(), FakeTTS()
    timings = warm_all(stt, tts, None)
    assert set(timings) == {"FakeSTT", "FakeTTS"}
    assert stt.is_warm and tts.is_warm


def test_warm_all_ignores_things_that_cannot_be_warmed() -> None:
    """It takes whatever the caller has, including retrieval tools, so it must
    not fall over on an object without ``warm()``."""
    assert warm_all(object(), None) == {}


# --- synthesis --------------------------------------------------------------


def test_speaking_emits_a_model_span_with_the_audio_produced() -> None:
    tracer = Tracer()
    tts = FakeTTS(tracer=tracer)
    tts.speak("Here are some leather boots.")
    span = next(s for s in tracer.spans if s.name == "tts.speak")
    assert span.kind is SpanKind.MODEL
    assert span.attributes["tts.chars"] == len("Here are some leather boots.")
    assert span.attributes["tts.audio_s"] > 0


def test_a_longer_reply_takes_longer_to_say() -> None:
    """Unlike Whisper's fixed 30 s window, synthesis scales with the text.

    That makes reply length a latency decision, so the property is pinned
    rather than left as a remark in a docstring.
    """
    tts = FakeTTS()
    short = tts.speak("Found it.")
    long = tts.speak("Here are ten leather ankle boots for women with a side zipper.")
    assert long.duration_s > short.duration_s


def test_realtime_factor_is_latency_over_audio() -> None:
    speech = Speech(
        audio=np.zeros(24_000, dtype=np.float32),
        sample_rate=24_000,
        model="x",
        latency_s=0.5,
    )
    assert speech.duration_s == pytest.approx(1.0)
    assert speech.realtime_factor == pytest.approx(0.5)


def test_realtime_factor_does_not_divide_by_zero_on_empty_audio() -> None:
    assert Speech(np.zeros(0, dtype=np.float32), 24_000, "x", latency_s=0.1).realtime_factor == 0.0


def test_a_round_trip_through_the_fakes_preserves_the_words() -> None:
    """The shape a turn uses: hear something, say something back."""
    stt = FakeSTT(transcripts=["in leather"])
    tts = FakeTTS()
    heard = stt.transcribe(speech_like(1.0))
    said = tts.speak(f"Showing {heard.text} shoes.")
    assert heard.text == "in leather"
    assert "in leather" in said.text


# --- capture ----------------------------------------------------------------


def test_a_silent_recording_is_recognised_before_the_model_runs() -> None:
    """Catching this at the microphone saves a ~430 ms call to be told so."""
    quiet = Recording(np.zeros(RATE, dtype=np.float32), RATE)
    assert quiet.is_silent
    assert quiet.duration_s == pytest.approx(1.0)


def test_speech_is_not_mistaken_for_silence() -> None:
    loud = Recording(speech_like(1.0, amplitude=0.1), RATE)
    assert loud.rms > SILENCE_RMS
    assert not loud.is_silent


def test_an_empty_room_counts_as_silence() -> None:
    """The regression that found the threshold was calibrated wrong.

    ``SILENCE_RMS`` began at 1e-3. The built-in microphone reads about 0.0020
    on an empty room, so a take with nothing said passed the check and went to
    the model anyway -- the guard was present and inert. Measured speech sits
    around 0.047, so the room floor must land on the silent side.
    """
    room_tone = Recording(speech_like(1.0, amplitude=0.002), RATE)
    assert room_tone.is_silent, "an empty room must not read as speech"


def test_the_threshold_sits_between_the_room_and_a_voice() -> None:
    """Both margins are asserted, so moving the constant breaks a test rather
    than silently disabling the check at one end or the other."""
    room, voice = 0.0020, 0.047
    assert room * 2 < SILENCE_RMS < voice / 2


def test_clipping_is_detectable() -> None:
    """Input at the rail transcribes badly and silently; surface it instead."""
    clipped = Recording(np.ones(RATE, dtype=np.float32), RATE)
    assert clipped.clipped
    assert not Recording(speech_like(1.0, 0.1), RATE).clipped


def test_an_empty_recording_has_no_duration_and_does_not_raise() -> None:
    empty = Recording(np.zeros(0, dtype=np.float32), RATE)
    assert empty.duration_s == 0.0
    assert empty.rms == 0.0
    assert empty.is_silent


# --- the package surface ----------------------------------------------------


def test_importing_the_package_does_not_import_the_heavy_models() -> None:
    """``shoesearch.speech`` is imported for its protocols by things that will
    never load a checkpoint, so the implementations stay lazy."""
    import sys

    for module in ("faster_whisper", "kokoro", "sounddevice"):
        sys.modules.pop(module, None)
    import importlib

    importlib.reload(importlib.import_module("shoesearch.speech"))
    assert "faster_whisper" not in sys.modules
    assert "kokoro" not in sys.modules
    assert "sounddevice" not in sys.modules


def test_an_unknown_attribute_still_raises_attribute_error() -> None:
    """The lazy ``__getattr__`` must not turn typos into silent ``None``."""
    import shoesearch.speech as speech

    with pytest.raises(AttributeError):
        _ = speech.NoSuchThing
