"""Record the shopper's utterances in a real voice, to settle D21.

``whisper_model_choice.py`` chose ``medium.en`` on Metal using **synthetic**
speech from Kokoro. That was enough to rank latency, because Whisper's encoder
consumes a fixed 30-second window whatever it is fed, but it is not enough to
rank accuracy: synthesised speech has no accent, no room, no breath and no
hesitation, so every error rate measured on it is a *floor* on the error
rather than an estimate of it. D21 stays proposed until the same phrases are
measured on a real voice.

This script gathers that voice. It records the same 43 utterances the scripted
shopper can produce, then
``whisper_model_choice.py --audio recorded`` re-runs the comparison on them.
If the ranking holds, D21 becomes agreed; if ``small.en`` closes the gap or
``medium.en`` opens one, the decision changes with evidence behind it.

**The recordings are personal voice data and never leave this machine.** They
are written under ``data/``, which is gitignored, and the repository is
public. Nothing here uploads anything.

Recording, not transcription, is the hard part to get right, so the script
guards the three ways a take goes wrong without the speaker noticing: too
quiet to contain speech, loud enough to clip, or cut off because the key was
released early. Each is checked and offered for a retake.

    uv run --extra speech python experiments/record_utterances.py
    uv run --extra speech python experiments/record_utterances.py --list-devices
    uv run --extra speech python experiments/whisper_model_choice.py --audio recorded
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shoesearch.config import load_config  # noqa: E402
from shoesearch.speech.capture import SILENCE_RMS, Microphone, Recording  # noqa: E402

#: Below this the take is almost certainly the key held with nothing said.
MIN_DURATION_S = 0.35
#: A three-word utterance that lasts this long usually means the microphone
#: was still running, which pads the clip with room noise.
LONG_DURATION_S = 12.0


def phrase_slug(phrase: str) -> str:
    """Stable filename for a phrase. Matches the spike's cache naming."""
    import re

    return re.sub(r"[^a-z0-9]+", "-", phrase.lower()).strip("-")[:60]


def verdict(recording: Recording) -> tuple[bool, str]:
    """Is this take usable, and if not, what went wrong?

    Returned rather than raised: a bad take is the normal case, not an error,
    and the speaker should be told which of the failures it was so the retake
    fixes the right thing.
    """
    if recording.duration_s < MIN_DURATION_S:
        return False, f"only {recording.duration_s:.2f}s long -- was anything said?"
    if recording.is_silent:
        return False, f"no speech detected (rms {recording.rms:.5f}) -- check the input device"
    if recording.clipped:
        return False, f"clipped at the rail (peak {recording.peak:.3f}) -- move back or turn down"
    if recording.duration_s > LONG_DURATION_S:
        return True, f"long at {recording.duration_s:.1f}s -- usable, but mostly silence?"
    return True, ""


def record_one(mic: Microphone, phrase: str) -> Recording | None:
    """One push-to-talk take. Enter starts, Enter stops, empty input skips."""
    print(f'\n  say:  "{phrase}"')
    answer = input("        [Enter] to start, or 's' to skip: ").strip().lower()
    if answer == "s":
        return None
    mic.start()
    input("        recording... [Enter] to stop ")
    recording = mic.stop()
    return recording


def check_levels(mic: Microphone) -> bool:
    """Measure this room, then this voice, before recording anything.

    The silence check is a fixed threshold (``SILENCE_RMS``), which is an
    assumption about one microphone in one room -- and that assumption has
    already been wrong once: at 1e-3 an empty room read as speech and the
    guard did nothing. So rather than trusting it, measure the actual noise
    floor here and say plainly if it sits too close to the threshold.
    """
    print("Room check. Stay quiet for two seconds.")
    input("        [Enter] when ready: ")
    floor = mic.record_for(2.0)
    print(f"        noise floor: rms {floor.rms:.5f}  (silence threshold {SILENCE_RMS:.3f})")

    if floor.rms >= SILENCE_RMS:
        print(
            "\n        This room is louder than the silence threshold, so a take with\n"
            "        nothing said would be accepted as speech. Record somewhere\n"
            "        quieter, or raise SILENCE_RMS above this floor and re-measure."
        )
        return False
    if floor.rms > SILENCE_RMS / 3:
        print("        (close to the threshold -- a quiet room would be safer)")

    print("\nVoice check. Say anything for a second or two.")
    take = record_one(mic, "(anything at all -- just checking the microphone)")
    if take is None:
        return True
    ok, note = verdict(take)
    headroom = take.rms / floor.rms if floor.rms else float("inf")
    print(
        f"        {'OK' if ok else 'PROBLEM'}: rms {take.rms:.4f}, peak {take.peak:.3f}, "
        f"{headroom:.0f}x above the room"
    )
    if note:
        print(f"        {note}")
    if not ok:
        print("\nFix the input first: --list-devices, then --device N.")
        return False
    if headroom < 5:
        print("        (speech is close to the room noise -- move nearer the microphone)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None, help="input device index or name")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument(
        "--redo",
        action="store_true",
        help="re-record phrases that already have a take (default: skip them, so a "
        "session can be interrupted and resumed)",
    )
    parser.add_argument("--limit", type=int, default=0, help="only the first N phrases")
    args = parser.parse_args()

    if args.list_devices:
        from shoesearch.speech.capture import list_devices

        print(list_devices())
        return 0

    from whisper_model_choice import shopper_utterances

    config = load_config()
    out_dir = config.paths.data_dir / "recordings"
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = shopper_utterances(PROJECT_ROOT / "eval" / "targets.json")
    phrases = list(counts)
    if args.limit:
        phrases = phrases[: args.limit]

    device = args.device
    if device is not None and str(device).isdigit():
        device = int(device)
    mic = Microphone(config, device=device)

    print(__doc__.split("\n\n")[0])
    print(f"\n{len(phrases)} phrases, written to {out_dir}")
    print("These are gitignored and stay on this machine.\n")

    # Two checks before any phrase is recorded. Discovering the wrong input
    # device on phrase 40 of 43 is the most annoying way for this to go wrong.
    try:
        if not check_levels(mic):
            return 1
    except KeyboardInterrupt:
        print("\nstopped.")
        return 1

    import soundfile as sf

    recorded, skipped = 0, 0
    try:
        for index, phrase in enumerate(phrases, start=1):
            path = out_dir / f"{phrase_slug(phrase)}.wav"
            if path.exists() and not args.redo:
                skipped += 1
                continue

            print(f"\n[{index}/{len(phrases)}] said {counts[phrase]}x across the 60 targets")
            while True:
                recording = record_one(mic, phrase)
                if recording is None:
                    break
                ok, note = verdict(recording)
                status = "OK" if ok else "PROBLEM"
                print(
                    f"        {status}: {recording.duration_s:.2f}s, "
                    f"rms {recording.rms:.4f}, peak {recording.peak:.3f}"
                )
                if note:
                    print(f"        {note}")
                if ok:
                    again = input("        [Enter] to keep, 'r' to redo: ").strip().lower()
                    if again != "r":
                        sf.write(str(path), recording.audio, config.speech.sample_rate)
                        recorded += 1
                        break
                else:
                    again = input("        [Enter] to retry, 's' to skip: ").strip().lower()
                    if again == "s":
                        break
    except KeyboardInterrupt:
        print("\n\nstopped -- what was recorded is saved, re-run to carry on.")

    takes = sorted(out_dir.glob("*.wav"))
    print(f"\n{recorded} recorded this run, {skipped} already had takes, {len(takes)} total")

    if takes:
        durations = []
        for path in takes:
            audio, rate = sf.read(str(path), dtype="float32")
            durations.append(len(audio) / rate)
        print(
            f"durations {min(durations):.2f}-{max(durations):.2f}s, "
            f"median {statistics.median(durations):.2f}s "
            f"({np.sum(durations) / 60:.1f} min of audio)"
        )

    missing = [p for p in phrases if not (out_dir / f"{phrase_slug(p)}.wav").exists()]
    if missing:
        print(f"\n{len(missing)} phrases still have no take; re-run to finish them.")
        for phrase in missing[:5]:
            print(f"  {phrase}")
        if len(missing) > 5:
            print(f"  ... and {len(missing) - 5} more")
    else:
        print("\nAll phrases recorded. Now settle D21 on a real voice:")
        print("  uv run --extra speech python experiments/whisper_model_choice.py --audio recorded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
