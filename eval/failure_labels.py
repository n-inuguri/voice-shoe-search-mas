"""Label recorded sessions against the MAST failure taxonomy.

MAST -- the Multi-Agent System Failure Taxonomy, Cemri et al., arXiv:2503.13657
-- is fourteen failure modes in three categories, built from 1,600+ annotated
traces with kappa = 0.88. The architecture doc has said since M1 that failed
sessions get labelled with a taxonomy adapted from it. This is that.

**Two honest limits, stated before any count.**

*First, MAST is a taxonomy for multi-agent systems.* Five of its fourteen modes
describe agents misreading each other, and three of our four architectures have
no second agent to misread. Applying all fourteen to V0 would manufacture
zeroes that look like findings. So each mode records which architectures it can
even apply to, and the report says so rather than printing 0.

*Second, a run file is not a full trace.* It records what the shopper said,
what was shown, which strategy ran and what was spoken back. It does **not**
record the messages agents sent each other, so the modes that are only visible
between agents -- information withholding, ignored input, conversation reset --
are undetectable here however many agents there are. They are listed as
undetectable rather than silently dropped, because a taxonomy reported with
five of its boxes quietly missing reads as a clean bill of health.

**Why rules and not an LLM judge.** The paper scales annotation with an
LLM-as-judge, and that is the right call for 1,600 traces across seven
frameworks. Here the detectors can be written as predicates over a trace and
the catalogue, which makes them deterministic, free, unit-testable and
inspectable -- and this project has now been bitten eleven times by measurement
it could not see inside. Where a rule cannot reach, the answer is "undetectable
from this trace", not a model's guess dressed as a count.

**Thresholds are a judgement and are named as such.** A positive request counts
as disobeyed when *nothing* on the page satisfies it; a negative request counts
as disobeyed when *most* of the page still carries the value the shopper
rejected. Both are choices. They are module constants so that a reader can see
them and a reviewer can move them.

One by-product worth stating plainly: the reasoning-action mismatch detector is
**H5**, the false-attribute-claim rate the architecture doc has listed as a
metric since M1 and which nothing has ever measured.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shoesearch.agents.v0_pipeline import (  # noqa: E402
    Slots,
    Vocabulary,
    extract_slots,
    negated_ranges,
    slot_key,
)
from shoesearch.config import Config, load_config  # noqa: E402
from shoesearch.retrieval.rocchio import satisfies, slot_values  # noqa: E402
from shoesearch.retrieval.search import fetch_items  # noqa: E402

#: A positive request is disobeyed when nothing shown satisfies it. The
#: strictest reading available: one satisfying shoe on the page means the
#: system did something with what it was told.
POSITIVE_DISOBEYED_WHEN_NONE_SATISFY = True

#: A negative request is disobeyed when more than this share of the page still
#: carries the rejected value. Not zero, because D45 measured that even the
#: best strategy leaves the old value on ~21% of the page -- a threshold of
#: "any" would label every turn and measure nothing.
NEGATIVE_DISOBEYED_ABOVE = 0.5

#: SQLite's default host-parameter ceiling is 999; stay well under it.
FETCH_CHUNK = 400

#: Similarity above which a reply counts as restating the shopper's sentence
#: rather than answering it. V2's own talker prompt forbids this in those
#: words -- "say it once; do not restate it afterwards in their words".
ECHO_RATIO = 0.8

#: Talking *about* the shopper instead of *to* them. V1's reply prompt
#: forbids this one explicitly.
THIRD_PERSON = ("the shopper", "the customer", "the user")

#: Slots whose values a reply either names or does not. Category and
#: sub-category are excluded: see :func:`reasoning_action_mismatch`.
CHECKABLE_SLOTS = ("brand", "material")


@dataclass(frozen=True)
class Mode:
    """One MAST failure mode, and what this project can say about it."""

    code: str
    name: str
    category: str
    #: Architectures the mode can apply to at all. Empty means all of them.
    applies_to: tuple[str, ...] = ()
    #: Why it cannot be detected here, if it cannot.
    undetectable: str = ""

    def applicable(self, architecture: str) -> bool:
        if not self.applies_to:
            return True
        return any(architecture.startswith(prefix) for prefix in self.applies_to)


#: Architectures whose reply *describes what was found*, which is the property
#: FM-2.6 and the speak-order observation both turn on.
#:
#: **V4 belongs here and was missing from it.** It owns no talker: every turn is
#: delegated to V0 or V1, and both of those describe results, so V4's reply is a
#: description like theirs. The test was a name prefix, V4 did not match, and the
#: consequence was that **V4's false-claim rate was printed as n/a rather than
#: measured** and V4 was described as speaking before retrieval. Its own numbers
#: contradicted that: V4 restates the request on 0.4% of turns, beside V0's 0.0%
#: and V1's 0.9% against V2's 16.2% and V3's 16.1%.
DESCRIBES_RESULTS: tuple[str, ...] = ("V0", "V1", "V4")


#: The fourteen, in the paper's order. ``applies_to`` is about the *system*,
#: ``undetectable`` about the *trace*; a mode can be applicable and still
#: unmeasurable, which is the honest answer for three of them.
MODES: tuple[Mode, ...] = (
    Mode("FM-1.1", "disobey task specification", "system design"),
    Mode("FM-1.2", "disobey role specification", "system design"),
    Mode("FM-1.3", "step repetition", "system design"),
    Mode("FM-1.4", "loss of conversation history", "system design"),
    Mode("FM-1.5", "unaware of termination conditions", "system design"),
    Mode(
        "FM-2.1",
        "conversation reset",
        "inter-agent misalignment",
        applies_to=("V2", "V3", "V4"),
        undetectable="run files record no inter-agent messages",
    ),
    Mode("FM-2.2", "fail to ask for clarification", "inter-agent misalignment"),
    Mode("FM-2.3", "task derailment", "inter-agent misalignment"),
    Mode(
        "FM-2.4",
        "information withholding",
        "inter-agent misalignment",
        applies_to=("V2", "V3", "V4"),
        undetectable="run files record no inter-agent messages",
    ),
    Mode(
        "FM-2.5",
        "ignored other agent's input",
        "inter-agent misalignment",
        applies_to=("V2", "V3", "V4"),
        undetectable="run files record no inter-agent messages",
    ),
    Mode(
        "FM-2.6",
        "reasoning-action mismatch",
        "inter-agent misalignment",
        applies_to=DESCRIBES_RESULTS,
        # V2 and V3 speak *before* retrieving and are told they have no
        # results, so their one utterance per turn is intent, not description.
        # Scoring it against the page would be a category error, not a
        # finding: there is no claim there to be false.
    ),
    Mode("FM-3.1", "premature termination", "task verification"),
    Mode(
        "FM-3.2",
        "no or incomplete verification",
        "task verification",
        undetectable="architecture-level, not per session: see verification_gap()",
    ),
    Mode(
        "FM-3.3",
        "incorrect verification",
        "task verification",
        applies_to=("V3",),
        undetectable="the critic's verdict is not recorded per turn",
    ),
)

BY_CODE = {mode.code: mode for mode in MODES}


@dataclass
class TurnView:
    """One turn with its ground truth attached, as the detectors need it."""

    index: int
    utterance: str
    shown: list[str]
    spoken: list[str]
    rows: dict[str, dict]
    previous_shown: list[str]

    @property
    def reply(self) -> str:
        return " ".join(self.spoken)

    def page(self) -> list[dict]:
        return [self.rows[item] for item in self.shown if item in self.rows]


def wanted_and_rejected(text: str, vocabulary: Vocabulary) -> tuple[dict[str, str], dict[str, str]]:
    """Slots the shopper asked for, and slots they asked to be rid of.

    ``extract_slots`` already drops negated spans (D31), so it gives the
    positive half directly. The negative half is the same parse run over only
    the negated spans, which is how V0 would have to be extended if it ever
    filtered on what was rejected rather than merely ignoring it.
    """
    positive = extract_slots(text, vocabulary).filled()
    spans = negated_ranges(text)
    if not spans:
        return positive, {}
    words = slot_key(text).split()
    negated_text = " ".join(
        word for position, word in enumerate(words) if any(s <= position < e for s, e in spans)
    )
    rejected = extract_slots(negated_text, vocabulary).filled() if negated_text else {}
    # A value cannot be both asked for and rejected in one breath; when the
    # parser says so, trust the positive reading, which is what V0 searches on.
    return positive, {k: v for k, v in rejected.items() if positive.get(k) != v}


def disobey_task_specification(turn: TurnView, wanted: dict, rejected: dict) -> bool:
    """Nothing shown satisfies what was asked, or most of it keeps what was not."""
    page = turn.page()
    if not page:
        return False
    for slot, value in wanted.items():
        if not any(satisfies(row, slot, [value]) for row in page):
            return True
    for slot, value in rejected.items():
        still = sum(1 for row in page if satisfies(row, slot, [value]))
        if still / len(page) > NEGATIVE_DISOBEYED_ABOVE:
            return True
    return False


def disobey_role_specification(turn: TurnView) -> bool:
    """Talks *about* the shopper instead of *to* them. Nothing else.

    **Two earlier drafts of this detector were wrong, both in the same way: they
    labelled prompted behaviour as failure.** The first counted any first-person
    opening and scored 99.8% -- but V2's talker is told to say what it is about
    to go looking for, so "I'm looking for..." is the prompt being obeyed. The
    second counted replies that closely restate the shopper's sentence and
    scored 16.4% -- but the talker is *designed* to restate the request, because
    it speaks before any shoe has been retrieved and a talker that described
    results would be inventing them.

    What survives is the one thing every reply prompt forbids in its own words:
    talking about the shopper in the third person. It is a narrow detector, and
    narrow is the point -- a wide one here measures the design, not the defect.
    The near-echo rate is still reported, as an observation rather than a label.
    """
    reply = turn.reply.strip().lower()
    return bool(reply) and any(phrase in reply for phrase in THIRD_PERSON)


def echoes_the_request(turn: TurnView) -> bool:
    """Reported, not labelled: how often a reply restates the request.

    For V2 and V3 this is the design. For V0 and V1, whose replies describe
    results, it would be a defect. Same measurement, opposite meaning, which
    is why it is not a MAST label.
    """
    reply = turn.reply.strip().lower()
    if not reply:
        return False
    return SequenceMatcher(None, reply, turn.utterance.strip().lower()).ratio() > ECHO_RATIO


def step_repetition(turn: TurnView) -> bool:
    """The page is exactly what it was last turn: the turn changed nothing."""
    return bool(turn.previous_shown) and turn.shown == turn.previous_shown


def loss_of_conversation_history(turn: TurnView, standing: dict[str, str]) -> bool:
    """A constraint from an *earlier* turn is no longer met by anything shown.

    ``standing`` holds what the shopper has asked for in previous turns only,
    so this is distinct from FM-1.1, which is about the current turn.
    """
    page = turn.page()
    if not page or not standing:
        return False
    return any(
        not any(satisfies(row, slot, [value]) for row in page) for slot, value in standing.items()
    )


def task_derailment(turn: TurnView, standing: dict[str, str], wanted: dict[str, str]) -> bool:
    """Nothing shown satisfies *any* accumulated constraint.

    Overlaps FM-1.1 and FM-1.4 by construction -- the paper's categories are
    not disjoint either -- but is strictly stronger than both: it fires only
    when the whole page has drifted off everything the shopper has said.
    """
    page = turn.page()
    combined = {**standing, **wanted}
    if not page or len(combined) < 2:
        return False
    return not any(
        satisfies(row, slot, [value]) for row in page for slot, value in combined.items()
    )


def supported_by_page(page: list[dict], slot: str, value: str) -> bool:
    """Does any shoe on the page carry this value, allowing for longer names?

    Exact overlap is too strict for prose. "athletic shoes" against a page of
    ``Sneakers and Athletic Shoes`` is a **true** statement, and an earlier
    version of this function called it false on 43.5% of V0's turns. A claim
    counts as supported when its words are a subset of some catalogue value's
    words.
    """
    want = set(value.casefold().replace("-", " ").split())
    return any(
        want <= set(str(actual).casefold().replace("-", " ").split())
        for row in page
        for actual in slot_values(row, slot)
    )


def reasoning_action_mismatch(turn: TurnView, vocabulary: Vocabulary) -> list[str]:
    """Attributes the reply claims that nothing on the page has. **This is H5.**

    **Only ``brand`` and ``material`` are checked**, and that restriction is
    the whole difference between a number and a mess. V0's slot parser exists
    to read *shopper requests* against a closed vocabulary; run over assistant
    prose it reads "ankle support" as a request for ankle boots and "heel
    counter" as a request for heels. Those are parser artefacts, not claims,
    and they were 43.5% of a first draft of this metric. Brands and materials
    are named explicitly or not at all, so a claim about them is a real claim.

    Negated spans are dropped by ``extract_slots``, so "no specific leather
    shoes were listed" is not a leather claim.
    """
    page = turn.page()
    if not page or not turn.reply.strip():
        return []
    claimed = extract_slots(turn.reply, vocabulary).filled()
    return [
        f"{slot}={value}"
        for slot, value in claimed.items()
        if slot in CHECKABLE_SLOTS and not supported_by_page(page, slot, value)
    ]


def fail_to_ask_clarification(turns: list[TurnView]) -> bool:
    """The session never asked the shopper anything, and ended unsatisfied."""
    return not any("?" in turn.reply for turn in turns)


@dataclass
class SessionLabels:
    architecture: str
    target_id: str
    seed: int
    satisfied: bool
    done_reason: str
    turns: int
    #: code -> how many turns carried it
    counts: Counter = field(default_factory=Counter)
    #: the false claims themselves, for reading rather than counting
    false_claims: list[str] = field(default_factory=list)


def label_session(
    session: dict,
    rows_for: Callable[[list[str]], dict[str, dict]],
    vocabulary: Vocabulary,
) -> SessionLabels:
    """Label one recorded session. Pure given ``rows_for``."""
    architecture = session["architecture"]
    labels = SessionLabels(
        architecture=architecture,
        target_id=session["target_id"],
        seed=session["seed"],
        satisfied=bool(session["satisfied_at"].get("5")),
        done_reason=session["done_reason"],
        turns=len(session["turns"]),
    )

    views: list[TurnView] = []
    previous: list[str] = []
    for index, record in enumerate(session["turns"]):
        shown = list(record.get("shown") or [])
        views.append(
            TurnView(
                index=index,
                utterance=record["utterance"],
                shown=shown,
                spoken=list(record.get("spoken") or []),
                rows=rows_for(shown),
                previous_shown=previous,
            )
        )
        previous = shown

    standing = Slots()
    for turn in views:
        wanted, rejected = wanted_and_rejected(turn.utterance, vocabulary)
        carried = standing.filled()

        if disobey_task_specification(turn, wanted, rejected):
            labels.counts["FM-1.1"] += 1
        if disobey_role_specification(turn):
            labels.counts["FM-1.2"] += 1
        if step_repetition(turn):
            labels.counts["FM-1.3"] += 1
        if loss_of_conversation_history(turn, carried):
            labels.counts["FM-1.4"] += 1
        if task_derailment(turn, carried, wanted):
            labels.counts["FM-2.3"] += 1
        if echoes_the_request(turn):
            labels.counts["echo"] += 1
        claims = reasoning_action_mismatch(turn, vocabulary)
        if claims:
            labels.counts["FM-2.6"] += 1
            labels.false_claims.extend(claims)

        standing = standing.merge(extract_slots(turn.utterance, vocabulary))

    # Session-level modes.
    first_satisfied = session.get("turns_to_satisfied")
    kept_going = (
        labels.satisfied
        and session["done_reason"] == "turn_limit"
        and bool(first_satisfied)
        # It found an acceptable shoe and ran to the limit anyway.
        and first_satisfied < labels.turns
    )
    if kept_going:
        labels.counts["FM-1.5"] += 1
    if not labels.satisfied and fail_to_ask_clarification(views):
        labels.counts["FM-2.2"] += 1
    if not labels.satisfied and session["done_reason"] == "abandoned":
        labels.counts["FM-3.1"] += 1
    return labels


def verification_gap(architecture: str) -> bool:
    """FM-3.2 is a property of the design, not of a session.

    Only V3 has a role whose job is to check the turn before it is spoken. For
    everything else the answer is the same in every session, so counting it per
    session would print a number that is really a fact about the architecture.
    """
    return not architecture.startswith("V3")


def rows_fetcher(config: Config) -> Callable[[list[str]], dict[str, dict]]:
    """Attribute rows, fetched in bulk once and served from memory."""
    cache: dict[str, dict] = {}

    def fetch(item_ids: list[str]) -> dict[str, dict]:
        missing = [item for item in dict.fromkeys(item_ids) if item not in cache]
        for start in range(0, len(missing), FETCH_CHUNK):
            cache.update(fetch_items(config, missing[start : start + FETCH_CHUNK]))
        return {item: cache[item] for item in item_ids if item in cache}

    return fetch


def report(labelled: list[SessionLabels]) -> None:
    by_arch: dict[str, list[SessionLabels]] = {}
    for labels in labelled:
        by_arch.setdefault(labels.architecture, []).append(labels)

    names = sorted(by_arch)
    print(f"{'':<8} {'mode':<34}" + "".join(f"{n:>12}" for n in names))
    print(f"{'':<8} {'':<34}" + "".join(f"{'per 100 turns':>12}" for _ in names))
    print("-" * (42 + 12 * len(names)))

    for mode in MODES:
        cells = []
        for name in names:
            sessions = by_arch[name]
            turns = sum(s.turns for s in sessions)
            if not mode.applicable(name):
                cells.append(f"{'n/a':>12}")
            elif mode.undetectable:
                cells.append(f"{'--':>12}")
            else:
                hits = sum(s.counts[mode.code] for s in sessions)
                cells.append(f"{100 * hits / turns:>12.1f}")
        print(f"{mode.code:<8} {mode.name:<34}" + "".join(cells))

    print()
    print(f"{'':<8} {'sessions':<34}" + "".join(f"{len(by_arch[n]):>12}" for n in names))
    turn_cells = "".join(f"{sum(s.turns for s in by_arch[n]):>12}" for n in names)
    print(f"{'':<8} {'turns':<34}" + turn_cells)
    print(
        f"{'':<8} {'satisfied@5':<34}"
        + "".join(
            f"{sum(s.satisfied for s in by_arch[n]) / len(by_arch[n]):>12.3f}" for n in names
        )
    )
    print(
        f"{'FM-3.2':<8} {'no verification step at all':<34}"
        + "".join(f"{'yes' if verification_gap(n) else 'no':>12}" for n in names)
    )

    print("\n=== design observations, not failure labels ===")
    for name in names:
        sessions = by_arch[name]
        turns = sum(s.turns for s in sessions)
        echo = sum(s.counts["echo"] for s in sessions)
        when = (
            "after results (describes them)"
            if name.startswith(DESCRIBES_RESULTS)
            else "before results (states intent)"
        )
        rate = 100 * echo / turns
        print(f"  {name:<9} speaks {when:<32} restates the request on {rate:4.1f}% of turns")
    print(
        "  V2 and V3 speak once per turn and that once is before retrieval, so neither\n"
        "  ever tells the shopper what was found. That is the design (the talker is given\n"
        "  no results on purpose), and it is why FM-2.6 cannot apply to them: there is no\n"
        "  claim about the page to be false. It also means their head start is not a\n"
        "  faster description, it is a different and emptier sentence."
    )

    print("\n=== H5: false attribute claims (FM-2.6), the rate nothing had measured ===")
    for name in names:
        if not BY_CODE["FM-2.6"].applicable(name):
            print(f"  {name:<9} n/a -- speaks before retrieving, so makes no claim about the page")
            continue
        sessions = by_arch[name]
        turns = sum(s.turns for s in sessions)
        hits = sum(s.counts["FM-2.6"] for s in sessions)
        claims = Counter(c for s in sessions for c in s.false_claims)
        top = ", ".join(f"{value} x{count}" for value, count in claims.most_common(4))
        print(f"  {name:<9} {hits:>4}/{turns} turns ({100 * hits / turns:4.1f}%)  {top}")
    print(
        "  Residual noise: 'Lace' is a catalogue material as well as half of 'Lace up',\n"
        "  the one collision extract_slots suppresses for requests but not for prose."
    )

    print("\n=== not detectable from a run file ===")
    for mode in MODES:
        if mode.undetectable:
            print(f"  {mode.code}  {mode.name:<34} {mode.undetectable}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        nargs="*",
        default=[
            "eval/runs/pilot-dev-negation-fixed.json",
            "eval/runs/reval-v2.json",
            "eval/runs/reval-v3.json",
        ],
        help="run files to label; the default is the shipped V0 and V1 plus V2 and V3 "
        "under tool parity (D42)",
    )
    parser.add_argument(
        "--failed-only", action="store_true", help="label only unsatisfied sessions"
    )
    args = parser.parse_args()

    config = load_config()
    vocabulary = Vocabulary.from_catalogue(config)
    fetch = rows_fetcher(config)

    labelled: list[SessionLabels] = []
    for path in args.runs:
        sessions = json.loads(Path(path).read_text())["sessions"]
        for session in sessions:
            if args.failed_only and session["satisfied_at"].get("5"):
                continue
            labelled.append(label_session(session, fetch, vocabulary))

    scope = "unsatisfied sessions only" if args.failed_only else "all sessions"
    print(f"MAST labelling over {len(labelled)} sessions ({scope})")
    print(f"runs: {', '.join(args.runs)}\n")
    report(labelled)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
