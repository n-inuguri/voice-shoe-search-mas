"""Microphone capture for push-to-talk (D9).

Turn-based and explicit: recording starts when the shopper asks for it and
stops when they let go. No voice-activity gate on the *capture* side, no
always-listening path. The VAD that matters is the one inside the
transcription (D21), which decides whether what was captured contained speech
at all.

``sounddevice`` (MIT, over PortAudio) is imported lazily, so importing this
module on a machine with no audio device -- CI, or a test run -- costs nothing
and raises nothing. Everything here works on plain arrays, so the recording
path and the from-a-file path converge immediately and the rest of the system
cannot tell them apart.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from shoesearch.config import Config, SpeechConfig

#: Below this RMS a recording is treated as nothing having been said. Whisper
#: with ``vad_filter`` would also return nothing, but catching it here saves a
#: ~430 ms model call to be told what the microphone already knew.
#:
#: **Measured, not guessed, because the guess was wrong.** This started at
#: 1e-3, which looked like a safely small number. The built-in microphone on
#: this machine reads **0.0020** on an empty room, so an empty room counted as
#: speech and the check did nothing. Speech reads about **0.047**, a factor of
#: 23 higher, and 0.01 is the geometric middle of that gap: roughly 5x above
#: the noise floor and 5x below speech.
#:
#: A fixed threshold is still an assumption about one microphone in one room.
#: ``experiments/record_utterances.py`` measures the actual noise floor at
#: startup and says so if it is close to this value, rather than letting a
#: noisy room quietly disable the check again.
SILENCE_RMS = 0.01


@dataclass
class Recording:
    """Captured audio, as 16 kHz mono float32."""

    audio: np.ndarray
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sample_rate if self.sample_rate else 0.0

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(np.square(self.audio)))) if len(self.audio) else 0.0

    @property
    def is_silent(self) -> bool:
        """Nothing worth sending to the model.

        A held-then-released key with no speech is the ordinary case, not an
        error: it should cost a turn that politely asks again, never a
        hallucinated "Thank you." treated as a search query.
        """
        return self.rms < SILENCE_RMS

    @property
    def peak(self) -> float:
        return float(np.max(np.abs(self.audio))) if len(self.audio) else 0.0

    @property
    def clipped(self) -> bool:
        """Input so loud it hit the rail, which hurts transcription quietly."""
        return self.peak >= 0.999


class Microphone:
    """Push-to-talk capture.

    Use it as a context manager around the time the key is held::

        with Microphone(config) as mic:
            ...                      # key is down
        recording = mic.recording    # key released

    or call :meth:`record_for` when the duration is known in advance, which is
    what the recording script and the tests use.
    """

    def __init__(
        self,
        config: Config | None = None,
        speech: SpeechConfig | None = None,
        device: int | str | None = None,
    ) -> None:
        self.config = config or Config()
        self.speech = speech or self.config.speech
        self.device = device
        self._frames: list[np.ndarray] = []
        self._stream: object = None
        self._lock = threading.Lock()
        self.recording: Recording | None = None

    # --- the explicit start/stop pair -------------------------------------

    def start(self) -> None:
        import sounddevice as sd

        with self._lock:
            self._frames = []

        def callback(indata, _frames, _time, status) -> None:  # noqa: ANN001
            # Runs on PortAudio's thread. Copy, because the buffer handed in
            # is reused for the next block; appending it directly yields a
            # recording of the final block repeated.
            with self._lock:
                self._frames.append(indata.copy())

        self._stream = sd.InputStream(
            samplerate=self.speech.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=callback,
        )
        self._stream.start()  # type: ignore[attr-defined]

    def stop(self) -> Recording:
        if self._stream is not None:
            self._stream.stop()  # type: ignore[attr-defined]
            self._stream.close()  # type: ignore[attr-defined]
            self._stream = None
        with self._lock:
            frames = list(self._frames)
            self._frames = []
        audio = (
            np.concatenate(frames).reshape(-1).astype(np.float32)
            if frames
            else np.zeros(0, dtype=np.float32)
        )
        self.recording = Recording(audio=audio, sample_rate=self.speech.sample_rate)
        return self.recording

    def __enter__(self) -> Microphone:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    # --- the fixed-duration convenience -----------------------------------

    def record_for(self, seconds: float) -> Recording:
        """Record for a known duration. Blocks."""
        self.start()
        time.sleep(seconds)
        return self.stop()


def list_devices() -> str:
    """Available audio devices, for working out which microphone is which."""
    import sounddevice as sd

    return str(sd.query_devices())
