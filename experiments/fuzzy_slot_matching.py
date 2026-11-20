"""Can a fuzzy slot matcher recover what the speech recogniser nearly heard?

``whisper_model_choice.py`` settled the checkpoint (D23) and left a residual:
on recorded speech, 13.4% of turns produce slots that differ from what the
shopper actually said. Reading them, most are not mishearings so much as
**near misses against a closed, known vocabulary**:

===========================  ==========================  ===================
said                         heard                       slot
===========================  ==========================  ===================
"in suede"                   "in swed"                   Suede -> nothing
"in patent leather"          "In pated leather"          -> Leather
"in faux leather"            "In Fox Leather"            -> Leather
"...firstwalker for boys"    "...first walker for boys"  Firstwalker -> nothing
===========================  ==========================  ===================

V0 matches slot values as exact substrings (``_longest_match``), so "swed"
misses "Suede" by one character and the whole material slot is lost. We have
all 63 materials and 21 sub-categories in the catalogue. The question is
whether matching them approximately recovers these turns -- **or quietly
invents slots nobody asked for**, which would be far worse than losing them.

That second half is the point of this experiment. A matcher that rescues nine
turns and corrupts twenty is a loss, and it would be invisible in an
end-to-end number: V0 would simply look worse and the agent would get the
blame. So recovery and false positives are measured separately, on different
corpora.

**Kill criteria, stated before running.** Adopt a fuzzy matcher only if, at
one threshold, it:

1. raises turn-weighted slot agreement on recorded speech by **>= 5 points**,
   and
2. makes no more **false claims** on clean text than exact matching already
   does, within a point -- a false claim being a slot filled with a value the
   target item does not have, judged against the catalogue, and
3. does not contradict what the reference phrases already extract.

Anything less and V0 keeps exact matching: losing a slot is recoverable in
conversation, inventing one is not.

    uv run --extra speech python experiments/fuzzy_slot_matching.py
    uv run --extra speech python experiments/fuzzy_slot_matching.py --checkpoint medium.en
    uv run --extra speech python experiments/fuzzy_slot_matching.py --templated 600
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shoesearch.agents.v0_pipeline import (  # noqa: E402
    COLOURS,
    Vocabulary,
    extract_slots,
)
from shoesearch.config import load_config  # noqa: E402

#: Thresholds swept. 0.0 is not "exact": distances are measured with spaces
#: removed, so 0.0 already matches "first walker" against "Firstwalker" at no
#: risk at all. The sweep therefore separates two different fixes -- word
#: boundaries, then genuine fuzziness -- instead of conflating them.
THRESHOLDS = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)


# --- matching ---------------------------------------------------------------


@lru_cache(maxsize=200_000)
def edit_distance(a: str, b: str) -> int:
    """Levenshtein over characters.

    Cached because the sweep compares the same windows against the same
    vocabulary at seven thresholds, and the vocabulary does not change.
    """
    if a == b:
        return 0
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                previous[j - 1]
                if ca == cb
                else 1 + min(previous[j - 1], previous[j], current[j - 1])
            )
        previous = current
    return previous[-1]


def soundex(word: str) -> str:
    """Classic Soundex, four characters.

    Written out rather than adding ``jellyfish`` for one function, as the
    project did for Levenshtein. Included because the single largest error --
    "suede" heard as "swed" -- is a *sounds-like* failure that edit distance
    handles badly: at four and five characters, one substitution plus one
    insertion is already 40% of the word.
    """
    codes = {
        **dict.fromkeys("bfpv", "1"),
        **dict.fromkeys("cgjkqsxz", "2"),
        **dict.fromkeys("dt", "3"),
        **dict.fromkeys("l", "4"),
        **dict.fromkeys("mn", "5"),
        **dict.fromkeys("r", "6"),
    }
    letters = [c for c in word.lower() if c.isalpha()]
    if not letters:
        return ""
    out = letters[0].upper()
    previous = codes.get(letters[0], "")
    for char in letters[1:]:
        code = codes.get(char, "")
        if code and code != previous:
            out += code
        # h and w are transparent: they do not separate repeated codes.
        if char not in "hw":
            previous = code
    return (out + "000")[:4]


def phonetic_key(phrase: str) -> str:
    """Soundex of each word, joined. Multi-word values stay distinguishable."""
    return "-".join(soundex(word) for word in phrase.split() if word)


def windows(words: Sequence[str], max_words: int) -> Iterator[tuple[int, str]]:
    """Every contiguous run of 1..max_words words, with its length."""
    for size in range(1, max_words + 1):
        for start in range(len(words) - size + 1):
            yield size, " ".join(words[start : start + size])


def fuzzy_match(
    text: str,
    table: Mapping[str, str],
    threshold: float,
    phonetic: bool,
) -> str | None:
    """The closest vocabulary value in ``table``, or None.

    Mirrors V0's ``_longest_match`` in its tie-breaking -- prefer the longer
    value, so "Sneakers and Athletic Shoes" still beats "Shoes" -- and adds
    distance as the first key, so a near-exact short match beats a sloppy long
    one. Spaces are stripped before comparing, which is what lets a threshold
    of 0.0 still repair word boundaries.
    """
    if not table:
        return None
    words = text.split()
    longest = max(len(value.split()) for value in table)
    best: tuple[float, int, str] | None = None
    for size, window in windows(words, min(longest + 1, len(words))):
        candidate = window.replace(" ", "")
        for lowered, original in table.items():
            target = lowered.replace(" ", "")
            if phonetic:
                if phonetic_key(window) != phonetic_key(lowered):
                    continue
                score = 0.0
            else:
                # Cheap length gate first: a distance this large cannot pass.
                if abs(len(candidate) - len(target)) > threshold * max(len(candidate), len(target)):
                    continue
                distance = edit_distance(candidate, target)
                score = distance / max(len(candidate), len(target))
                if score > threshold:
                    continue
            key = (score, -len(target), original)
            if best is None or key < best:
                best = key
        del size
    return None if best is None else best[2]


def fuzzy_slots(
    text: str,
    vocabulary: Vocabulary,
    threshold: float,
    phonetic: bool = False,
) -> dict[str, str]:
    """V0's slot extraction with approximate matching instead of exact.

    Colour is deliberately left exact. It is a short hand-written list of
    common words, and "black"/"block"/"blank" are one edit apart: fuzzing it
    buys nothing the catalogue vocabulary needs and risks a lot.

    **This matches each table independently, as V0 did before D25's span
    arbitration.** Not updated, because the comparison it exists for is
    already settled: fuzzy matching was rejected on a like-for-like baseline,
    and every later fix has made exact matching better. The rows below
    therefore understate the fuzzy matchers, and the rejection holds a
    fortiori. Re-implement this if the question is ever genuinely reopened.
    """
    lowered = " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())
    slots: dict[str, str] = {}
    for name, table in (
        ("sub_category", vocabulary.sub_categories),
        ("category", vocabulary.categories),
        ("gender", vocabulary.genders),
        ("material", vocabulary.materials),
        ("closure", vocabulary.closures),
    ):
        match = fuzzy_match(lowered, table, threshold, phonetic)
        if match:
            slots[name] = match
    for colour in COLOURS:
        if f" {colour} " in f" {lowered} ":
            slots["colour"] = colour
            break
    return slots


# --- corpora ----------------------------------------------------------------


def transcribe_recordings(
    phrases: Sequence[str], recordings: Path, config: object, checkpoint: str = ""
) -> dict[str, str]:
    """What the recogniser actually heard, per phrase.

    **Every setting comes from ``config.speech``**, not from literals here.
    Hard-coding them is how this diverged from production once already: the
    checkpoint spike scored with ``vad_filter=False`` while D21 made it
    mandatory, and because VAD trims audio before the encoder sees it, the two
    disagreed on transcripts and therefore on which checkpoint was better.
    """
    from faster_whisper import WhisperModel

    from shoesearch.speech.stt import load_wav

    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    from whisper_model_choice import _slug

    speech = config.speech  # type: ignore[attr-defined]
    model = WhisperModel(
        checkpoint or speech.stt_model,
        device=speech.stt_device,
        compute_type=speech.stt_compute_type,
    )
    heard: dict[str, str] = {}
    for phrase in phrases:
        path = recordings / f"{_slug(phrase)}.wav"
        if not path.exists():
            continue
        audio = load_wav(path, speech.sample_rate)
        segments, _ = model.transcribe(
            audio,
            beam_size=speech.stt_beam_size,
            language=speech.stt_language,
            vad_filter=speech.stt_vad_filter,
        )
        heard[phrase] = "".join(segment.text for segment in segments).strip()
    return heard


# --- measurement ------------------------------------------------------------


def recovery(
    heard: Mapping[str, str],
    counts: Mapping[str, int],
    vocabulary: Vocabulary,
    threshold: float | None,
    phonetic: bool = False,
) -> tuple[float, list[tuple[str, str, dict, dict, int]]]:
    """Turn-weighted share of turns whose slots survive transcription.

    Truth is V0's *exact* extraction on what the shopper actually said: the
    phrases are built from catalogue values, so exact matching on correct text
    is correct by construction. ``threshold=None`` measures V0 as it stands.
    """
    agreed = total = 0
    misses: list[tuple[str, str, dict, dict, int]] = []
    for phrase, transcript in heard.items():
        weight = counts[phrase]
        total += weight
        want = extract_slots(phrase, vocabulary).filled()
        got = (
            extract_slots(transcript, vocabulary).filled()
            if threshold is None
            else fuzzy_slots(transcript, vocabulary, threshold, phonetic)
        )
        if want == got:
            agreed += weight
        else:
            misses.append((phrase, transcript, want, got, weight))
    return (agreed / total if total else 0.0), misses


#: Slots the catalogue can adjudicate. Colour is excluded: it is a
#: hand-written list, not a catalogue facet, so no item attribute can confirm
#: or refute it.
JUDGEABLE = ("category", "sub_category", "gender", "material", "closure")


def spurious_slots(
    queries: Sequence[object],
    attributes: Mapping[str, object],
    vocabulary: Vocabulary,
    threshold: float | None,
    phonetic: bool = False,
) -> tuple[float, list[tuple[str, dict, dict]]]:
    """Share of clean queries where a matcher claims a value the item lacks.

    **Truth is the target item's own catalogue attributes**, not V0's exact
    extraction. Judging against exact extraction was wrong twice over: it is
    the thing under test, and it is already known to miss values that really
    are there. Measured that way, "slipper flats" matching the *Slippers*
    category scored as damage when it is simply correct -- and before the
    ``slot_key`` fix, half the "damage" was fuzzy matching repairing hyphens.

    A matcher is only charged here when it asserts something false: a slot
    value the target item does not actually have. ``threshold=None`` measures
    V0's exact matching, which is charged by the same rule.
    """
    wrong: list[tuple[str, dict, dict]] = []
    judged = 0
    for query in queries:
        target = getattr(query, "target_id", None)
        if target is None or target not in attributes:
            continue
        judged += 1
        item = attributes[target]
        text = query.text  # type: ignore[attr-defined]
        got = (
            extract_slots(text, vocabulary).filled()
            if threshold is None
            else fuzzy_slots(text, vocabulary, threshold, phonetic)
        )
        claimed = {
            slot: value
            for slot, value in got.items()
            if slot in JUDGEABLE and not item.satisfies(slot, [value])  # type: ignore[attr-defined]
        }
        if claimed:
            truth = {
                slot: item.values_for(slot)  # type: ignore[attr-defined]
                for slot in claimed
            }
            wrong.append((text, claimed, truth))
    return (len(wrong) / judged if judged else 0.0), wrong


def constraint_violations(
    queries: Sequence[object],
    vocabulary: Vocabulary,
    threshold: float | None,
    phonetic: bool = False,
) -> tuple[float, list[tuple[str, dict, dict]]]:
    """The same charge against the handwritten set, which has no target item.

    Those queries state acceptable values per slot instead, so a matcher is
    charged when it fills a *constrained* slot with a value outside that list.
    An unconstrained slot is not judged: the phrasing is natural, so silence
    about a slot is not a claim that the slot is absent.
    """
    wrong: list[tuple[str, dict, dict]] = []
    for query in queries:
        text = query.text  # type: ignore[attr-defined]
        constraints: dict[str, list[str]] = query.constraints  # type: ignore[attr-defined]
        got = (
            extract_slots(text, vocabulary).filled()
            if threshold is None
            else fuzzy_slots(text, vocabulary, threshold, phonetic)
        )
        claimed = {
            slot: value
            for slot, value in got.items()
            if slot in constraints and value.lower() not in {v.lower() for v in constraints[slot]}
        }
        if claimed:
            wrong.append((text, claimed, {s: constraints[s] for s in claimed}))
    return (len(wrong) / len(queries) if queries else 0.0), wrong


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="", help="override the configured checkpoint (default: config)"
    )
    parser.add_argument("--templated", type=int, default=400, help="clean queries to probe")
    parser.add_argument("--recovery-bar", type=float, default=0.05, help="points required")
    parser.add_argument("--damage-bar", type=float, default=0.01, help="clean-text changes")
    args = parser.parse_args()

    config = load_config()
    if not config.paths.db_path.exists():
        print(f"no catalogue at {config.paths.db_path}; run the ingest first.")
        return 2
    recordings = config.paths.data_dir / "recordings"
    if not any(recordings.glob("*.wav")):
        print(f"no recordings in {recordings}; run record_utterances.py first.")
        return 2

    vocabulary = Vocabulary.from_catalogue(config)
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    from whisper_model_choice import shopper_utterances

    counts = shopper_utterances(PROJECT_ROOT / "eval" / "targets.json")
    phrases = list(counts)

    checkpoint = args.checkpoint or config.speech.stt_model
    print(
        f"transcribing {len(phrases)} takes with {checkpoint}, "
        f"beam {config.speech.stt_beam_size}, vad {config.speech.stt_vad_filter} ...",
        flush=True,
    )
    heard = transcribe_recordings(phrases, recordings, config, args.checkpoint)
    print(f"  {len(heard)} transcripts, {sum(counts[p] for p in heard)} spoken turns")

    print(f"building {args.templated} templated queries and the handwritten set ...")
    from eval.query_sets import build_templated, load_attributes, load_handwritten

    attributes = load_attributes(config)
    templated = build_templated(config, attributes, count=args.templated)
    handwritten_path = PROJECT_ROOT / "eval" / "handwritten_queries.json"
    handwritten = load_handwritten(handwritten_path)
    print(f"  {len(templated)} templated, {len(handwritten)} handwritten")

    baseline, _ = recovery(heard, counts, vocabulary, threshold=None)
    base_t, _ = spurious_slots(templated, attributes, vocabulary, None)
    base_h, _ = constraint_violations(handwritten, vocabulary, None)

    print("\n" + "=" * 78)
    print("RECOVERY vs FALSE CLAIMS")
    print("=" * 78)
    print(
        f"{'matcher':22} {'recovered':>10} {'slots':>7} "
        f"{'templated':>10} {'handwritten':>12} {'refs':>8}"
    )
    print(
        f"{'exact (V0 today)':22} {'--':>10} {baseline:7.3f} "
        f"{base_t:10.1%} {base_h:12.1%} {'ok':>8}"
    )

    rows: list[tuple[str, float, float, float, bool]] = []
    settings: list[tuple[str, float, bool]] = [(f"fuzzy @ {t:.2f}", t, False) for t in THRESHOLDS]
    settings.append(("phonetic (soundex)", 0.0, True))

    for label, threshold, phonetic in settings:
        rate, _ = recovery(heard, counts, vocabulary, threshold, phonetic)
        damage_t, _ = spurious_slots(templated, attributes, vocabulary, threshold, phonetic)
        damage_h, _ = constraint_violations(handwritten, vocabulary, threshold, phonetic)
        # Third kill criterion: the 43 reference phrases must still extract
        # what they extract today. Fuzziness may *add* a slot that is really
        # there, so this allows supersets and forbids contradictions.
        refs_ok = all(
            fuzzy_slots(p, vocabulary, threshold, phonetic).items()
            >= extract_slots(p, vocabulary).filled().items()
            for p in phrases
        )
        rows.append((label, rate, damage_t, damage_h, refs_ok))
        print(
            f"{label:22} {rate - baseline:+10.3f} {rate:7.3f} "
            f"{damage_t:10.1%} {damage_h:12.1%} {'ok' if refs_ok else 'CONTRADICTS':>8}"
        )

    print(
        "\n'recovered' is the gain over V0's exact matching, turn-weighted over the\n"
        "179 spoken turns. 'templated' and 'handwritten' are **false claims**: the\n"
        "share of clean queries where the matcher fills a slot with a value the\n"
        "target item does not have, judged against the catalogue rather than against\n"
        "exact matching. Exact matching is charged by the same rule, so its own rate\n"
        "is the thing to beat -- not zero. 'refs' checks the 43 reference phrases\n"
        "still extract at least what they extract today.\n"
        "Threshold 0.00 is not 'exact': distances ignore spaces, so it repairs word\n"
        "boundaries ('first walker' -> Firstwalker) and nothing else."
    )

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    # The false-claim bar is relative to exact matching, not to zero: V0
    # already makes some, so the question is whether fuzziness adds more.
    passing = [
        r
        for r in rows
        if r[1] - baseline >= args.recovery_bar and r[2] <= base_t + args.damage_bar and r[4]
    ]
    print(
        f"bars: recovery >= {args.recovery_bar:+.2f} turn-weighted, "
        f"false claims on templated text <= exact's {base_t:.1%} + {args.damage_bar:.1%}, "
        "reference phrases intact"
    )
    if not passing:
        print("\nNo matcher met all three. V0 keeps exact matching.")
        print("Losing a slot is recoverable in conversation; inventing one is not.")
        return 1
    best = max(passing, key=lambda r: (round(r[1], 4), -r[2]))
    print(f"\n{len(passing)} of {len(rows)} met all three bars.")
    print(
        f"Best: {best[0]} -- slot agreement {baseline:.3f} -> "
        f"{best[1]:.3f} ({best[1] - baseline:+.3f})"
    )
    print(
        f"  false claims: templated {best[2]:.1%} against exact's {base_t:.1%}, "
        f"handwritten {best[3]:.1%} against {base_h:.1%}"
    )

    _, misses = recovery(
        heard,
        counts,
        vocabulary,
        next(t for label, t, _ in settings if label == best[0]),
        next(p for label, _, p in settings if label == best[0]),
    )
    if misses:
        print(f"\nStill wrong at {best[0]}:")
        for said, transcript, want, got, weight in sorted(misses, key=lambda m: -m[4]):
            print(f'  {weight:3d}x  "{said}" -> "{transcript}"')
            print(f"        {want or '{}'} -> {got or '{}'}")
    print(
        "\nOne speaker, one room. This says a fuzzy matcher helps *these* errors;\n"
        "it is not a general claim about speech recognition or about accents."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
