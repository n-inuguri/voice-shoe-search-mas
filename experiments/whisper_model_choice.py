"""Which faster-whisper checkpoint should V1 listen with?

The M2 brief says "faster-whisper STT". It does not say *which* checkpoint, and
the usual advice ("medium is better, small is faster") is written for people
transcribing podcasts. This project transcribes something very different.

**The utterance distribution is the whole story.** Run the scripted shopper over
all 60 targets and you get 179 utterances, 43 of them distinct, with a median
length of **three words**: "in leather", "with a zipper", "in suede". The
longest is nine. Almost nothing in the STT literature is tuned for this.

Two consequences, and this experiment exists to check both.

1. **Latency should be roughly independent of how short the utterance is.**
   Whisper's encoder consumes a fixed 30-second log-mel window by design --
   3000 frames, zero-padded -- so a 0.8-second "in suede" costs the encoder
   exactly what a 25-second sentence costs. If that holds, the encoder is the
   dominant term at our lengths and the model choice is mostly a choice of
   encoder size:

   | | encoder | relative work (layers x d^2) |
   |---|---|---|
   | ``small.en``  | 12 layers, d=768  | 1.0x |
   | ``medium.en`` | 24 layers, d=1024 | 3.6x |

   If instead latency tracks audio duration, that reasoning is wrong and
   ``medium.en`` is far cheaper here than the table suggests.

2. **Very short audio is where Whisper hallucinates**, not where it mis-spells.
   A three-word clip gives the decoder almost no context, and the failure mode
   is confident invented text ("Thank you for watching!") rather than a wrong
   letter. Word error rate averaged over 43 phrases would hide that completely,
   so this also counts *catastrophic* turns: a transcript that shares no word
   with what was said. One of those costs a whole turn of the conversation.

Audio is synthesised with Kokoro (the TTS side of the same M2 item), so this
pass is reproducible and costs nothing. **Synthetic speech is clean**, so every
accuracy number here is a floor on the error: a model that fumbles "espadrille"
spoken perfectly will fumble it worse spoken by a person in a room. Read the
accuracy columns as "could this model possibly be good enough", never as
"this is how well it will do". ``record_utterances.py`` gathers the real audio
that settles it.

Kill criteria, fixed before running anything:

- **Latency**: p95 of a single transcription must be <= 1,000 ms, which is 12.5%
  of the 8 s budget to show results. A checkpoint that misses this is out,
  however accurate.
- **Accuracy**: >= 0.95 exact match on these 43 clean phrases. Below that on
  *synthetic* speech means it cannot be rescued on real speech.
- **Hallucination**: must reach 0 invented transcripts on silence under some
  setting. A model that talks when nobody spoke is unusable behind
  push-to-talk, where a mis-timed release produces exactly that input.

Relates to D21 (proposed, STT checkpoint choice). The dependency lives in the
``speech`` extra rather than ``experiments`` because ``src/shoesearch/speech/``
is about to import it -- see the note in this directory's README.

    uv run --extra speech python experiments/whisper_model_choice.py
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: ``eval/`` is deliberately outside the installed package, so running a script
#: from ``experiments/`` cannot import it: Python puts the *script's* directory
#: on the path, not the working directory. The phrases under test have to come
#: from the real shopper rather than a copy, or this measures invented audio.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shoesearch.config import load_config  # noqa: E402

SAMPLE_RATE = 16_000
KOKORO_RATE = 24_000
WARM_PHRASE = "in leather"

#: Checkpoint, device, CTranslate2 compute type, beam width.
#:
#: ``int8`` is the sane CPU default; ``float32`` on ``medium.en`` is included
#: once to show what the quantisation costs, because quoting int8 numbers
#: without that comparison hides an assumption.
#:
#: The ``mps`` rows exist because CTranslate2 prints a startup tip advertising
#: an experimental Metal backend, which the faster-whisper README does not
#: mention at all. On CPU no configuration met both bars -- ``small.en`` was
#: fast and not accurate enough, ``medium.en`` accurate and 2.5x over budget --
#: so whether Metal closes that gap decides the whole question.
GRID: tuple[tuple[str, str, str, int], ...] = (
    ("small.en", "cpu", "int8", 1),
    ("small.en", "cpu", "int8", 5),
    ("medium.en", "cpu", "int8", 1),
    ("medium.en", "cpu", "int8", 5),
    ("medium.en", "cpu", "float32", 5),
    ("small.en", "mps", "float16", 1),
    ("medium.en", "mps", "float16", 1),
    ("medium.en", "mps", "float16", 5),
    ("medium.en", "mps", "int8_float16", 1),
)

#: Durations the same clip is padded to, for the fixed-window probe.
PAD_TO_SECONDS = (1.0, 3.0, 10.0, 25.0)


# --- the phrases the shopper actually says ----------------------------------


def shopper_utterances(targets_path: Path) -> Counter[str]:
    """Every distinct thing ``ScriptedShopper`` can say, with how often it says it.

    Built from the shopper's own ``_phrase`` so the audio under test is the
    project's real utterance distribution rather than phrases invented here.

    The **counts matter**. There are 43 distinct utterances but 179 spoken
    turns, and they are nowhere near uniform: "in leather" accounts for 27 of
    them, while a dozen phrases occur once. An unweighted exact-match rate
    treats a failure on "in leather" and a failure on "in full-grain leather"
    as the same event, when the first would break one turn in seven and the
    second one turn in 179.
    """
    from eval.shopper import FALLBACK_SHAPE, REVEAL_ORDER, _phrase

    targets = json.loads(targets_path.read_text())
    seen: Counter[str] = Counter()
    for target in targets:
        attributes = target["attributes"]
        order = (
            REVEAL_ORDER
            if "sub_category" in attributes
            else (FALLBACK_SHAPE, *(s for s in REVEAL_ORDER if s != "sub_category"))
        )
        opening = [s for s in order[:2] if s in attributes]
        if opening:
            said = " ".join(_phrase(s, attributes[s][0]) for s in opening)
            seen[f"I'm looking for {said}"] += 1
        for slot in order[2:]:
            if slot in attributes:
                seen[_phrase(slot, attributes[slot][0])] += 1
    return seen


# --- audio ------------------------------------------------------------------


def synthesise(phrases: Sequence[str], cache_dir: Path, voice: str) -> dict[str, np.ndarray]:
    """Speak each phrase with Kokoro, cached on disk as 16 kHz mono float32.

    Cached by voice and phrase so a re-run costs nothing, per the project's
    rule about expensive artifacts.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    clips: dict[str, np.ndarray] = {}

    pipeline = None
    for phrase in phrases:
        path = cache_dir / f"{voice}-{_slug(phrase)}.npy"
        if path.exists():
            clips[phrase] = np.load(path)
            continue
        if pipeline is None:
            from kokoro import KPipeline  # imported late: it loads 327 MB

            print("  loading Kokoro ...", flush=True)
            pipeline = KPipeline(lang_code=voice[0])
        audio = np.concatenate(
            [chunk.audio.numpy() for chunk in pipeline(phrase, voice=voice)]
        ).astype(np.float32)
        audio = _resample(audio, KOKORO_RATE, SAMPLE_RATE)
        np.save(path, audio)
        clips[phrase] = audio
    return clips


def load_recorded(phrases: Sequence[str], recordings_dir: Path) -> dict[str, np.ndarray]:
    """Load real takes gathered by ``record_utterances.py``.

    This is the pass that settles D21. Synthetic speech ranks latency fine --
    the encoder window is fixed, so it cannot tell the difference -- but it
    cannot rank accuracy, because it has no accent, no room and no breath.

    Phrases with no take are **left out rather than substituted**: scoring a
    mix of recorded and synthesised audio would produce one number meaning two
    different things, which is worse than scoring fewer phrases.
    """
    from shoesearch.speech.stt import load_wav

    clips: dict[str, np.ndarray] = {}
    for phrase in phrases:
        path = recordings_dir / f"{_slug(phrase)}.wav"
        if path.exists():
            clips[phrase] = load_wav(path, SAMPLE_RATE)
    return clips


def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """24 kHz from Kokoro to the 16 kHz Whisper expects.

    Resampling once here keeps it out of the timed section: what we want to
    measure is the model, not an audio decode.
    """
    from math import gcd

    from scipy.signal import resample_poly

    divisor = gcd(source_rate, target_rate)
    return resample_poly(audio, target_rate // divisor, source_rate // divisor).astype(np.float32)


def _slug(phrase: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", phrase.lower()).strip("-")[:60]


def pad_to(audio: np.ndarray, seconds: float) -> np.ndarray:
    """Pad (or trim) a clip to an exact duration with digital silence."""
    want = int(seconds * SAMPLE_RATE)
    if len(audio) >= want:
        return audio[:want]
    return np.concatenate([audio, np.zeros(want - len(audio), dtype=np.float32)])


# --- transcription ----------------------------------------------------------


@dataclass
class Runner:
    """One loaded checkpoint, with its load cost recorded."""

    checkpoint: str
    compute_type: str
    beam_size: int
    device: str = "cpu"
    load_s: float = 0.0
    model: object = None

    def load(self, cpu_threads: int) -> None:
        """Build the model, timing it.

        ``device`` is an axis rather than a constant on purpose. The
        faster-whisper README documents only ``cpu`` and ``cuda``, and
        CTranslate2's own docs say ``auto`` always picks CPU -- but this build
        prints a startup tip offering an experimental MPS backend, so the
        honest thing is to measure it rather than repeat the documentation.
        MPS is not free even when it is faster: it puts STT on the same device
        as the CLIP encoder and whatever Ollama is doing.
        """
        from faster_whisper import WhisperModel

        started = time.perf_counter()
        self.model = WhisperModel(
            self.checkpoint,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=cpu_threads,
        )
        self.load_s = time.perf_counter() - started

    def transcribe(self, audio: np.ndarray, *, vad: bool = False) -> tuple[str, float]:
        """Return the transcript and the wall time it took.

        ``model.transcribe`` returns a **generator** of segments and does
        almost no work until it is consumed. Timing it without draining the
        generator measures setup only -- about 2 ms -- and would have made
        every checkpoint here look identically fast.
        """
        started = time.perf_counter()
        segments, _info = self.model.transcribe(  # type: ignore[union-attr]
            audio,
            language="en",
            beam_size=self.beam_size,
            vad_filter=vad,
        )
        text = "".join(segment.text for segment in segments)
        return text, time.perf_counter() - started

    @property
    def label(self) -> str:
        return f"{self.checkpoint}/{self.device}/{self.compute_type}/beam{self.beam_size}"


# --- scoring ----------------------------------------------------------------

_PUNCTUATION = re.compile(r"[^a-z0-9' ]+")

#: Contractions, expanded on **both** sides before anything is compared.
#:
#: This was missing, and synthetic speech hid it completely. Kokoro *says*
#: "I'm" as a contraction and Whisper writes it back as "I'm", so reference
#: and hypothesis agreed and the omission cost nothing. A real speaker makes
#: the same two syllables and Whisper writes "I am" -- a flawless
#: transcription that this scorer called an error, on 60 of the 179 turns
#: (33.5%), identically in all nine configurations.
#:
#: That last detail is the tell worth remembering: when every configuration
#: fails on exactly the same phrases, the fault is in the scorer, not in any
#: model.
#:
#: Expanding is Whisper's own convention (its ``EnglishTextNormalizer`` does
#: the same), and because it is applied to reference and hypothesis alike it
#: cannot flatter a model. It only stops a *writing* convention being counted
#: as a *hearing* error.
_CONTRACTIONS = {
    "i'm": "i am",
    "i've": "i have",
    "i'd": "i would",
    "i'll": "i will",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "what's": "what is",
    "let's": "let us",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "won't": "will not",
    "can't": "cannot",
    "couldn't": "could not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "you're": "you are",
    "they're": "they are",
    "we're": "we are",
    "you've": "you have",
}


def expand_contractions(text: str) -> str:
    """Rewrite contractions to their long form, word by word."""
    return " ".join(_CONTRACTIONS.get(word, word) for word in text.split())


def boundary_only(reference: str, hypothesis: str) -> bool:
    """Would joining or splitting words alone make these identical?

    Separates two failures that look the same in a diff and are not the same
    thing: "firstwalker" heard as "first walker" (the catalogue's spelling is
    the odd one) from "in suede" heard as "in a sphere" (the model was
    wrong). Both still count as misses -- see ``normalise`` -- but they are
    labelled, so the boundary class can never be mistaken for mishearing.
    """
    return reference.replace(" ", "") == hypothesis.replace(" ", "")


def slot_view(text: str, vocabulary: object) -> dict[str, str]:
    """What V0 would actually extract from this text.

    Exact match is a *proxy*. Nothing downstream compares strings to the
    script: V0 fills slots from the catalogue vocabulary and searches on
    those, so the question that decides whether a transcript is good enough
    is whether it yields the same slots the shopper's own words would.

    Measured with V0's own ``extract_slots``, not a copy of it, so this
    cannot drift away from the thing it is predicting.
    """
    from shoesearch.agents.v0_pipeline import extract_slots

    return extract_slots(text, vocabulary).filled()  # type: ignore[arg-type]


def normalise(text: str) -> str:
    """Lowercase, strip punctuation, expand contractions, collapse whitespace.

    Whisper writes "In leather." for "in leather"; scoring that as an error
    would measure its capitalisation policy, not its hearing. The same
    argument applies to "I am" for "I'm", which is why ``_CONTRACTIONS``
    exists.

    It deliberately does **not** collapse word boundaries, which costs every
    checkpoint one apparent error: Zappos spells a sub-category "Firstwalker",
    solid, and Whisper hears the two words a person actually says, "first
    walker". The model is right and the reference is a retail-catalogue
    artifact. Normalising that away would hide a problem that outlives this
    experiment -- V0 matches slot values as strings, so a shopper saying
    "first walker" will not match the catalogue's "firstwalker" either.
    Better to let it show up here than to discover it in the pilot.
    """
    return expand_contractions(" ".join(_PUNCTUATION.sub(" ", text.lower()).split()))


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """Levenshtein distance over words, and the reference length.

    Written out rather than pulling in ``jiwer``: it is twelve lines, and the
    project does not add a dependency to compute an edit distance.
    """
    ref, hyp = reference.split(), hypothesis.split()
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        current = [i]
        for j, h in enumerate(hyp, start=1):
            current.append(
                previous[j - 1] if r == h else 1 + min(previous[j - 1], previous[j], current[j - 1])
            )
        previous = current
    return previous[-1], len(ref)


@dataclass
class Scored:
    label: str
    load_s: float
    latencies: list[float] = field(default_factory=list)
    exact: int = 0
    total: int = 0
    errors: int = 0
    ref_words: int = 0
    #: Transcripts sharing no word at all with what was said.
    catastrophic: list[tuple[str, str]] = field(default_factory=list)
    #: (said, heard, how many of the 179 spoken turns use this phrase).
    mismatches: list[tuple[str, str, int]] = field(default_factory=list)
    weighted_exact: int = 0
    weighted_total: int = 0
    #: V0's slot vocabulary, when the catalogue is available. Without it the
    #: slot columns are simply not reported, rather than reported as zero.
    vocabulary: object | None = None
    weighted_slot_agree: int = 0
    #: (said, heard, slots from what was said, slots from what was heard, weight).
    slot_misses: list[tuple[str, str, dict[str, str], dict[str, str], int]] = field(
        default_factory=list
    )

    def add(self, said: str, heard: str, elapsed: float, weight: int = 1) -> None:
        reference, hypothesis = normalise(said), normalise(heard)
        self.latencies.append(elapsed)
        self.total += 1
        correct = reference == hypothesis
        self.exact += correct
        self.weighted_total += weight
        self.weighted_exact += weight if correct else 0
        if not correct:
            self.mismatches.append((said, heard.strip(), weight))
        if self.vocabulary is not None:
            said_slots = slot_view(said, self.vocabulary)
            heard_slots = slot_view(heard, self.vocabulary)
            if said_slots == heard_slots:
                self.weighted_slot_agree += weight
            else:
                self.slot_misses.append((said, heard.strip(), said_slots, heard_slots, weight))
        errors, length = word_errors(reference, hypothesis)
        self.errors += errors
        self.ref_words += length
        if not set(reference.split()) & set(hypothesis.split()):
            self.catastrophic.append((said, heard.strip()))

    @property
    def wer(self) -> float:
        return self.errors / self.ref_words if self.ref_words else 0.0

    @property
    def exact_rate(self) -> float:
        return self.exact / self.total if self.total else 0.0

    @property
    def turn_exact_rate(self) -> float:
        """Exact match weighted by how often each phrase is actually spoken.

        This is the number that predicts how many *turns* survive, which is
        what the conversation cares about. The unweighted rate beside it
        answers a different question: how many of the phrase *types* work.
        """
        return self.weighted_exact / self.weighted_total if self.weighted_total else 0.0

    @property
    def slot_rate(self) -> float | None:
        """Turn-weighted share of turns where V0 would extract the same slots.

        ``None`` when no vocabulary was available, so a missing catalogue
        reads as "not measured" rather than as a score of zero.
        """
        if self.vocabulary is None or not self.weighted_total:
            return None
        return self.weighted_slot_agree / self.weighted_total

    def p(self, percentile: float) -> float:
        ordered = sorted(self.latencies)
        if not ordered:
            return 0.0
        index = min(len(ordered) - 1, int(round(percentile / 100 * (len(ordered) - 1))))
        return ordered[index]


# --- probes -----------------------------------------------------------------


def probe_fixed_window(runner: Runner, clip: np.ndarray) -> list[tuple[float, float]]:
    """Time the same words padded to several durations.

    If Whisper's 30-second window is really fixed, these should be flat. A
    rising line would mean the encoder cost scales with audio length after all,
    which would change which checkpoint is affordable.
    """
    timings = []
    for seconds in PAD_TO_SECONDS:
        padded = pad_to(clip, seconds)
        runner.transcribe(padded)  # discard a first pass at this shape
        elapsed = statistics.median(runner.transcribe(padded)[1] for _ in range(3))
        timings.append((seconds, elapsed))
    return timings


def probe_silence(runner: Runner) -> dict[str, str]:
    """What does it say when nobody spoke?

    Push-to-talk makes this routine: release the key a moment early and the
    model is handed near-silence. Whisper is known to fill that with invented
    text, so this checks both the raw behaviour and whether the VAD filter
    suppresses it.
    """
    silence = np.zeros(int(2.0 * SAMPLE_RATE), dtype=np.float32)
    rng = np.random.default_rng(17)
    faint = (rng.normal(0, 1e-4, int(2.0 * SAMPLE_RATE))).astype(np.float32)
    out = {}
    for name, audio in (("digital silence", silence), ("room-noise floor", faint)):
        out[f"{name}, vad off"] = runner.transcribe(audio, vad=False)[0].strip()
        out[f"{name}, vad on"] = runner.transcribe(audio, vad=True)[0].strip()
    return out


def probe_threads(
    checkpoint: str,
    compute_type: str,
    beam: int,
    clip: np.ndarray,
    counts: Sequence[int],
) -> list[tuple[int, float]]:
    """Does giving CTranslate2 more cores help, or hurt?

    This machine reports 15 cores, but only 5 of them are performance cores;
    the other 10 are efficiency cores. CTranslate2's default (``cpu_threads=0``)
    lets it choose, and a thread pool spread across efficiency cores can run
    *slower* than a smaller pool pinned to fast ones, because every matmul
    waits on its slowest thread. Worth knowing before declaring a checkpoint
    unaffordable: the default might simply be a bad default here.
    """
    timings = []
    for count in counts:
        runner = Runner(checkpoint, compute_type, beam)
        runner.load(count)
        runner.transcribe(clip)  # discard the first pass
        elapsed = statistics.median(runner.transcribe(clip)[1] for _ in range(5))
        timings.append((count, elapsed))
        del runner
    return timings


# --- reporting --------------------------------------------------------------


def summarise(
    results: Sequence[Scored], budget_ms: float, exact_bar: float, source: str = "synthetic"
) -> None:
    print("\n" + "=" * 78)
    count = results[0].total if results else 0
    print(f"TRANSCRIPTION, {count} distinct shopper utterances, {source} speech")
    print("=" * 78)
    print(
        f"{'config':38} {'load':>7} {'p50':>8} {'p95':>8} "
        f"{'exact':>7} {'/turn':>7} {'slots':>7} {'WER':>7} {'cat':>4}"
    )
    for scored in results:
        verdict = "" if scored.p(95) * 1000 <= budget_ms else "  <- over budget"
        slots = scored.slot_rate
        slot_cell = f"{slots:7.3f}" if slots is not None else f"{'--':>7}"
        print(
            f"{scored.label:38} {scored.load_s:6.2f}s "
            f"{scored.p(50) * 1000:7.1f}ms {scored.p(95) * 1000:7.1f}ms "
            f"{scored.exact_rate:7.3f} {scored.turn_exact_rate:7.3f} {slot_cell} "
            f"{scored.wer:7.3f} {len(scored.catastrophic):4d}{verdict}"
        )
    print(
        "\n'exact' counts the 43 phrase types equally; '/turn' weights each by how\n"
        "often the shopper says it across the 179 turns. They diverge exactly when\n"
        "the failures land on common phrases, which is the case worth catching.\n"
        "'slots' is the one that decides anything: the share of turns where V0's own\n"
        "extract_slots pulls the same slots out of what was heard as out of what was\n"
        "said. A transcript can miss a word and still search identically."
    )
    for scored in results:
        if scored.mismatches:
            boundary = sum(
                w for s, h, w in scored.mismatches if boundary_only(normalise(s), normalise(h))
            )
            note = f", {boundary} of them word-boundary only" if boundary else ""
            print(f"\n  {scored.label} missed{note}:")
            for said, heard, weight in sorted(scored.mismatches, key=lambda m: -m[2]):
                share = weight / scored.weighted_total * 100
                tag = " [boundary]" if boundary_only(normalise(said), normalise(heard)) else ""
                print(f'    {weight:3d}x ({share:4.1f}% of turns)  "{said}" -> "{heard}"{tag}')
    for scored in results:
        if scored.slot_misses:
            print(f"\n  {scored.label}, turns where V0 would search differently:")
            for said, heard, want, got, weight in sorted(scored.slot_misses, key=lambda m: -m[4]):
                share = weight / scored.weighted_total * 100
                print(f'    {weight:3d}x ({share:4.1f}% of turns)  "{said}" -> "{heard}"')
                print(f"         slots {want or '{}'} -> {got or '{}'}")
    print(
        f"\nbars: p95 <= {budget_ms:.0f} ms, exact >= {exact_bar:.2f}, "
        "catastrophic = transcripts sharing no word with what was said"
    )


def _flat_enough(timings: Iterable[tuple[float, float]]) -> bool:
    values = [t for _, t in timings]
    return max(values) <= 1.25 * min(values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", default="af_heart", help="Kokoro voice id")
    parser.add_argument("--cpu-threads", type=int, default=0, help="0 lets CTranslate2 choose")
    parser.add_argument("--budget-ms", type=float, default=1000.0)
    parser.add_argument("--exact-bar", type=float, default=0.95)
    parser.add_argument("--limit", type=int, default=0, help="use only N phrases (smoke test)")
    parser.add_argument(
        "--sweep-threads",
        action="store_true",
        help="only sweep CPU thread counts, to check the default is not the bottleneck",
    )
    parser.add_argument("--device", default="", help="restrict the grid to 'cpu' or 'mps'")
    parser.add_argument(
        "--no-vad",
        dest="vad",
        action="store_false",
        help="score with VAD off, which is what this did before 2026-11-20 and is "
        "*not* how the system runs (D21). Kept so the difference can be shown.",
    )
    parser.add_argument(
        "--audio",
        choices=("synthetic", "recorded"),
        default="synthetic",
        help="synthetic speaks the phrases with Kokoro; recorded uses the takes from "
        "record_utterances.py, which is what moves D21 from proposed to agreed",
    )
    args = parser.parse_args()

    config = load_config()
    targets = PROJECT_ROOT / "eval" / "targets.json"
    counts_by_phrase = shopper_utterances(targets)
    phrases = list(counts_by_phrase)
    if args.limit:
        phrases = phrases[: args.limit]

    lengths = [len(p.split()) for p in phrases]
    spoken = sum(counts_by_phrase[p] for p in phrases)
    print(
        f"{len(phrases)} distinct utterances over {spoken} spoken turns, "
        f"{min(lengths)}-{max(lengths)} words, median {statistics.median(lengths):.0f}"
    )
    most = counts_by_phrase.most_common(3)
    print("  most common: " + ", ".join(f'"{p}" x{c}' for p, c in most))

    if args.audio == "recorded":
        recordings = config.paths.data_dir / "recordings"
        print(f"loading recorded takes from {recordings} ...")
        clips = load_recorded(phrases, recordings)
        if not clips:
            print(
                "  no recordings found. Gather them first:\n"
                "    uv run --extra speech python experiments/record_utterances.py"
            )
            return 1
        # Only score phrases that have a take. Padding the rest with
        # synthesised audio would give one number meaning two things.
        phrases = [p for p in phrases if p in clips]
        covered = sum(counts_by_phrase[p] for p in phrases)
        print(
            f"  {len(clips)} takes, covering {covered} of {spoken} spoken turns "
            f"({covered / spoken:.0%})"
        )
    else:
        cache = config.paths.cache_dir / "speech-spike"
        print(f"synthesising with Kokoro into {cache} ...")
        clips = synthesise(phrases, cache, args.voice)

    durations = [len(clips[p]) / SAMPLE_RATE for p in phrases]
    print(
        f"  {len(phrases)} clips, {min(durations):.2f}-{max(durations):.2f} s, "
        f"median {statistics.median(durations):.2f} s"
    )

    if args.sweep_threads:
        import os

        counts = [1, 2, 4, 5, 8, 10, os.cpu_count() or 8]
        counts = sorted({c for c in counts if c > 0})
        clip = clips[phrases[0]]
        print("\n" + "=" * 78)
        print(f"CPU THREADS, median of 5, phrase: {phrases[0]!r}")
        print("=" * 78)
        print(f"{'config':30} " + "  ".join(f"{c:>5}t" for c in counts))
        for checkpoint, compute_type, beam in (
            ("small.en", "int8", 1),
            ("medium.en", "int8", 1),
            ("medium.en", "float32", 1),
        ):
            timings = probe_threads(checkpoint, compute_type, beam, clip, counts)
            row = "  ".join(f"{t * 1000:5.0f}" for _, t in timings)
            best = min(timings, key=lambda pair: pair[1])
            print(f"{checkpoint + '/' + compute_type:30} {row}   best: {best[0]}t")
        print(
            "\n0 (the default CTranslate2 picks) is measured separately in the main run;\n"
            "this machine has 5 performance cores and 10 efficiency cores."
        )
        return 0

    # V0's slot vocabulary, if the catalogue has been ingested. Optional on
    # purpose: this spike is about choosing a checkpoint and should still run
    # on a machine that has not built the catalogue yet.
    vocabulary: object | None = None
    if config.paths.db_path.exists():
        from shoesearch.agents.v0_pipeline import Vocabulary

        vocabulary = Vocabulary.from_catalogue(config)
        print("V0 slot vocabulary loaded; 'slots' column is live")
    else:
        print(f"no catalogue at {config.paths.db_path}; skipping the 'slots' column")

    results: list[Scored] = []
    windows: dict[str, list[tuple[float, float]]] = {}
    silences: dict[str, dict[str, str]] = {}

    for checkpoint, device, compute_type, beam in GRID:
        if args.device and device != args.device:
            continue
        runner = Runner(checkpoint, compute_type, beam, device=device)
        print(f"\nloading {runner.label} ...", flush=True)
        try:
            runner.load(args.cpu_threads)
        except Exception as error:  # noqa: BLE001 - an unsupported backend is a result
            print(f"  unavailable: {error}")
            continue
        print(f"  loaded in {runner.load_s:.2f} s")

        # One throwaway pass: the first call compiles and allocates, exactly
        # the cold start the CLIP encoder taught us to pay outside a turn.
        runner.transcribe(clips[phrases[0]], vad=args.vad)

        # **With VAD on, matching production.** This scored with it off until
        # 2026-11-20, which measured a configuration the system never runs:
        # D21 made `vad_filter=True` mandatory, and VAD trims the audio before
        # the encoder sees it, so it changes transcripts and not just silence
        # handling ("in suede" is heard as "in swed" without it and "in
        # swivel" with it). The two probes below deliberately keep their own
        # setting: the window probe pads with silence, which VAD would trim,
        # defeating the thing it measures.
        scored = Scored(runner.label, runner.load_s, vocabulary=vocabulary)
        for phrase in phrases:
            heard, elapsed = runner.transcribe(clips[phrase], vad=args.vad)
            scored.add(phrase, heard, elapsed, weight=counts_by_phrase[phrase])
        results.append(scored)

        windows[runner.label] = probe_fixed_window(runner, clips[phrases[0]])
        silences[runner.label] = probe_silence(runner)
        del runner

    summarise(results, args.budget_ms, args.exact_bar, source=args.audio)

    print("\n" + "=" * 78)
    print("IS THE ENCODER WINDOW REALLY FIXED? same words, padded with silence")
    print("=" * 78)
    header = "  ".join(f"{s:>6.0f}s" for s in PAD_TO_SECONDS)
    print(f"{'config':38} {header}")
    for label, timings in windows.items():
        row = "  ".join(f"{t * 1000:6.0f}" for _, t in timings)
        flat = "flat" if _flat_enough(timings) else "SCALES with duration"
        print(f"{label:38} {row}   {flat}")

    print("\n" + "=" * 78)
    print("WHAT DOES IT SAY WHEN NOBODY SPOKE?")
    print("=" * 78)
    for label, probes in silences.items():
        print(f"\n{label}")
        for name, text in probes.items():
            shown = f'"{text}"' if text else "(silence)"
            print(f"   {name:28} {shown}")

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    # The bar is applied to the turn-weighted rate: a model that only fails on
    # phrases nobody says is a better model than one that fails on "in leather".
    passing = [
        s
        for s in results
        if s.p(95) * 1000 <= args.budget_ms and s.turn_exact_rate >= args.exact_bar
    ]
    # Reported whether or not the exact bar passes, because it is the number
    # that predicts the pilot. The exact bar is left exactly as D21 agreed it;
    # moving a bar after seeing the data is how M1's go/no-go went wrong.
    measured = [s for s in results if s.slot_rate is not None]
    if measured:
        print("\nTurns where V0 would search identically, within the latency budget:")
        for scored in sorted(measured, key=lambda s: -(s.slot_rate or 0)):
            over = "" if scored.p(95) * 1000 <= args.budget_ms else "   (over budget)"
            print(
                f"  {scored.label:38} slots {scored.slot_rate:.3f}   "
                f"p95 {scored.p(95) * 1000:6.0f} ms{over}"
            )
        print(
            "\nThis is evidence, not a verdict: the agreed D21 bar is exact match, and\n"
            "swapping in a kinder metric after seeing the numbers is precisely the\n"
            "mistake D15 made. Changing the bar is a decision to record, not a default."
        )

    if not passing:
        print("\nNo configuration met both bars. Do not pick one on latency alone.")
        return 1
    best = max(passing, key=lambda s: (round(s.turn_exact_rate, 3), -s.p(95)))
    print(f"{len(passing)} of {len(results)} configurations met both bars.")
    print(f"Best within budget: {best.label}")
    print(
        f"  p50 {best.p(50) * 1000:.0f} ms, p95 {best.p(95) * 1000:.0f} ms, "
        f"exact {best.exact_rate:.3f} by phrase / {best.turn_exact_rate:.3f} by turn, "
        f"WER {best.wer:.3f}"
    )
    if args.audio == "synthetic":
        print(
            "\nClean synthetic speech only. These accuracy numbers are a floor on the\n"
            "error, not an estimate of it: confirm on recorded audio before D21 moves\n"
            "from proposed to agreed.\n"
            "  uv run --extra speech python experiments/record_utterances.py"
        )
    else:
        print(
            "\nRecorded speech, one speaker. This is what D21 was waiting for, and it\n"
            "ranks accuracy honestly -- but one voice in one room is not a claim about\n"
            "speakers in general. Say so wherever these numbers are quoted."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
