"""Speech in and speech out.

Three pieces, each behind a protocol so the fakes and the real models are
interchangeable: :mod:`capture` (microphone, push-to-talk), :mod:`stt`
(faster-whisper) and :mod:`tts` (Kokoro).

Implementations are imported lazily by name. Importing this package must not
drag in 1.8 GB of model code, because the eval harness, the tests and anything
text-only import it for the protocols and the dataclasses alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from shoesearch.speech.stt import (
    FakeSTT,
    SpeechToText,
    Transcript,
    load_wav,
    resample,
)
from shoesearch.speech.tts import FakeTTS, Speech, TextToSpeech

if TYPE_CHECKING:
    from shoesearch.speech.capture import Microphone, Recording
    from shoesearch.speech.stt import WhisperSTT
    from shoesearch.speech.tts import KokoroTTS

__all__ = [
    "FakeSTT",
    "FakeTTS",
    "KokoroTTS",
    "Microphone",
    "Recording",
    "Speech",
    "SpeechToText",
    "TextToSpeech",
    "Transcript",
    "WhisperSTT",
    "load_wav",
    "resample",
    "warm_all",
]

#: Name to the module it lives in, for the lazy import below.
_LAZY = {
    "WhisperSTT": "shoesearch.speech.stt",
    "KokoroTTS": "shoesearch.speech.tts",
    "Microphone": "shoesearch.speech.capture",
    "Recording": "shoesearch.speech.capture",
}


def __getattr__(name: str) -> Any:
    """Import the heavy implementations only when someone names one.

    ``WhisperSTT`` and ``KokoroTTS`` pull in faster-whisper and torch-backed
    Kokoro respectively; ``Microphone`` needs an audio device. A test that only
    wants ``FakeSTT`` should pay for none of that.
    """
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(module_name), name)


def warm_all(*models: Any) -> dict[str, float]:
    """Warm every model that was passed, and report what each cost.

    There are now three lazily-loaded models in an online turn -- the CLIP text
    encoder, the Whisper checkpoint and the Kokoro pipeline -- and each one
    puts its load inside the first turn that touches it if nobody pays it
    first. Three separately-remembered ``warm()`` calls is three chances to
    forget one and quietly publish a distorted first-turn latency, which is
    exactly the bug M1 shipped with the encoder.

    Anything with a ``warm()`` method is accepted, including the retrieval
    tools, so the caller does not need to know which kinds of model exist.
    """
    timings: dict[str, float] = {}
    for model in models:
        if model is None:
            continue
        warm = getattr(model, "warm", None)
        if warm is None:
            continue
        timings[type(model).__name__] = warm()
    return timings
