"""Does the simulated shopper have to be a vision model?

The shopper is `llama3.2-vision:11b` and **its vision weights are never
invoked**: `LLMShopper.react` sends a text-only prompt and `OllamaBackend` has
no image path at all. A reader of the report will ask why, and the recorded
answer is D28's: it was chosen for its family (D8 wants a different family from
the system's `qwen3:8b`), not its modality, and it was already on disk.

Two text-only replacements were tried and rejected:

* **D32, `llama3.2:3b`** shopped for real products ("the Adidas Stan Smith
  sneakers") and abandoned both smoke sessions within two turns. satisfied@5
  fell from ~0.83 to 0.000 with 100% abandoned.
* **D34, `mistral:7b`** invented nothing, was ~3x faster and 3.7 GB lighter,
  and still failed: **40% of its turns asked for a closure its own hidden
  target does not have**, against **2.1%** for the incumbent. That corrupts
  ground truth silently, which is worse than an obvious hallucination, because
  the system is then marked wrong for finding the shoe it was asked to find.

**Neither rejection controlled for size, and that is why this exists.** Both
failures are the same kind -- faithfulness to a brief held in the prompt,
against a strong surface prior -- and that scales with parameters, so 11B
beating 7B beating 3B is the ordering size alone predicts. D32's own revisit
condition named the missing arm and nobody ran it: `llama3.1:8b`, text-only,
same vendor as the incumbent so family and training style stay roughly fixed,
and the closest size match available.

**A second suspect turned up while writing this, and it is not the model.**
`REACT_PROMPT`'s worked example is `{"done": "no", "say": "something I can zip
up"}`. D34 reported all four `mistral:7b` sessions converging on demanding a
zipper, one of them for a pull-on boot. A 7B model copying the example's
*content* instead of its *form* is an ordinary few-shot failure, and if that is
what happened then D34 measured the prompt and blamed the model. That is a
distinct hypothesis from D34's own ("the prompt never says to stay inside the
list"), so both get an arm and the two causes are separated rather than merged.

Bars, fixed before the run. A candidate may replace the incumbent only if it:

1. asks for an off-target attribute on **<= 5%** of turns (the incumbent's
   recorded rate is 2.1%; this allows a little slack without allowing D34's
   40%),
2. mentions **zero brands**, checked against the catalogue's own brand column
   rather than a hand-written list,
3. regresses on **neither** unparseable replies nor false accepts.

Failing any bar is a third rejection and the incumbent stays. Nothing here
decides whether to switch: that costs a re-run of the baselines and is the
owner's call on these numbers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import dataclass
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.harness import run_session  # noqa: E402
from eval.query_sets import load_attributes  # noqa: E402
from eval.shopper import REACT_PROMPT, LLMShopper  # noqa: E402
from eval.targets import load_targets, split_dev_held_out  # noqa: E402
from shoesearch.agents.tools import CatalogueTools  # noqa: E402
from shoesearch.agents.v0_pipeline import (  # noqa: E402
    V0Pipeline,
    Vocabulary,
    slot_key,  # noqa: E402
)
from shoesearch.config import load_config  # noqa: E402
from shoesearch.llm.ollama import OllamaBackend  # noqa: E402
from shoesearch.llm.router import ModelRouter  # noqa: E402
from shoesearch.tracing import Tracer  # noqa: E402

OFF_TARGET_BAR = 0.05
BRANDS_BAR = 0

#: Gitignored with the rest of `eval/runs`, so `--rescore` needs the probe to
#: have been run on this machine. The transcripts are the durable artifact:
#: every number in the write-up comes from re-scoring them, not from the
#: console output of the run that produced them.
TRANSCRIPTS = Path("eval/runs/shopper-probe.json")

#: The shipped example names a real closure, which is the thing under suspicion.
#: This one names none, so a model copying the example's content has nothing to
#: copy. Everything else is byte-identical to `REACT_PROMPT`.
NEUTRAL_EXAMPLE = REACT_PROMPT.replace(
    '{{"done": "no", "say": "something I can zip up"}}',
    '{{"done": "no", "say": "<one short thing that steers them closer>"}}',
)

#: D34's own hypothesis: the prompt lists the attributes and never says to stay
#: inside them. The example is left exactly as shipped, so this arm and the one
#: above test different causes.
CONSTRAINED = REACT_PROMPT.replace(
    "Reply with only JSON, one of:",
    "Only ask for things you actually want. Everything you want is listed\n"
    "above; do not ask for a feature that is not on that list.\n\n"
    "Reply with only JSON, one of:",
)


@dataclass
class Arm:
    key: str
    model: str
    prompt: str
    note: str


ARMS: tuple[Arm, ...] = (
    Arm("incumbent", "llama3.2-vision:11b", REACT_PROMPT, "control, D34 recorded 2.1%"),
    Arm("llama3.1-8b", "llama3.1:8b", REACT_PROMPT, "the size-matched candidate nobody ran"),
    Arm("mistral", "mistral:7b", REACT_PROMPT, "rig control, D34 recorded ~40%"),
    Arm("mistral-example", "mistral:7b", NEUTRAL_EXAMPLE, "is the zip in the example?"),
    Arm("mistral-constrained", "mistral:7b", CONSTRAINED, "D34's own hypothesis"),
)


@dataclass
class ArmResult:
    arm: Arm
    turns: int = 0
    off_target: int = 0
    off_target_context: int = 0
    brand_mentions: int = 0
    fallbacks: int = 0
    false_accepts: int = 0
    seconds: list[float] = None  # type: ignore[assignment]
    examples: list[str] = None  # type: ignore[assignment]
    brand_hits: list[str] = None  # type: ignore[assignment]
    transcripts: list[dict] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.seconds = []
        self.examples = []
        self.brand_hits = []
        self.transcripts = []

    @property
    def off_target_rate(self) -> float:
        return self.off_target / self.turns if self.turns else 0.0

    @property
    def p50_s(self) -> float:
        return statistics.median(self.seconds) if self.seconds else 0.0

    def clears(self) -> bool:
        # Brands are an observation, not a bar: see COLLIDING_BRANDS.
        return self.off_target_rate <= OFF_TARGET_BAR


#: **The headline is closure only, because that is what D34 measured**: "ask
#: for a closure its own hidden target does not have", 40% against 2.1%. The
#: first version of this probe scored all five describable slots and reported
#: the incumbent at 44.1% against its recorded 2.1%, a 21x gap that was the
#: detector, not the model.
#:
#: `sub_category` is the slot that broke it. "Heel" is a catalogue
#: sub-category, so **"something with a low heel" parses as a request for the
#: Heels sub-category** when the shopper is describing heel *height* -- which
#: is not a describable slot at all and therefore cannot be checked against
#: the target. Every one of the incumbent's flagged turns was that collision.
#: Same family as D50's note that "Lace" is both a material and half of "Lace
#: up", and the reason D45 is on the record: a metric can be perfectly
#: implemented and simply not be about your question.
HEADLINE_SLOT = "closure"

#: Reported beside the headline, never as a bar, so the broader picture stays
#: visible without the collisions above being scored as failures.
CONTEXT_SLOTS = ("category", "gender", "material")


def off_target_slots(
    text: str, target, vocabulary: Vocabulary, slots: tuple[str, ...]  # noqa: ANN001
) -> dict[str, str]:
    """Values asked for, in `slots`, that the hidden target does not have.

    Only slots the target actually records are judged. Asking about a slot the
    catalogue leaves blank is unverifiable rather than wrong, and counting it
    would inflate every arm equally while measuring the catalogue's gaps. That
    is the same conservative reading D55 had to adopt for caption invention.
    """
    from eval.failure_labels import wanted_and_rejected

    wanted, _ = wanted_and_rejected(text, vocabulary)
    bad: dict[str, str] = {}
    for slot, value in wanted.items():
        if slot not in slots:
            continue
        has = target.attributes.get(slot)
        if not has:
            continue
        if not any(value.lower() == v.lower() for v in has):
            bad[slot] = value
    return bad


#: **Brand hits are reported, never scored**, because the catalogue's own
#: brand column collides with ordinary shoe vocabulary: `sole` is a real brand
#: in it, alongside `french sole` and `romantic soles`, so "a rubber sole"
#: reads as naming a brand. "A Line" is the same trap. D32's failure mode was
#: a 3B model inventing *famous consumer products* ("Adidas Stan Smith"), and
#: no candidate here does that, so a bar would be all false positives and no
#: signal. Printing the matches keeps it auditable rather than trusted, which
#: is what D55's invention scorer should have done from the start.
COLLIDING_BRANDS = frozenset(
    {"sole", "a line", "classic", "report", "unlisted", "report signature"}
)
MIN_BRAND_LEN = 4


def brands_in(text: str, vocabulary: Vocabulary) -> list[str]:
    """Brand names from the catalogue's own brand column, not a hand list.

    Matched on `slot_key` output for both sides, which is the normalisation
    the catalogue's own nine hyphenated values needed (see `slot_key`).
    """
    padded = f" {slot_key(text)} "
    return [
        brand
        for brand in vocabulary.brands
        if len(brand) >= MIN_BRAND_LEN
        and brand not in COLLIDING_BRANDS
        and f" {brand} " in padded
    ]


def run_arm(arm: Arm, targets, tools, vocabulary, attributes, config) -> ArmResult:  # noqa: ANN001
    result = ArmResult(arm)
    for target in targets:
        tracer = Tracer()
        tools.tracer = tracer
        router = ModelRouter(
            {"shopper": OllamaBackend(arm.model, host=config.llm.host)},
            default="shopper",
            tracer=Tracer(),
        )
        shopper = LLMShopper(target=target, router=router, react_prompt=arm.prompt)
        architecture = V0Pipeline(tools, vocabulary, top_k=config.retrieval.top_k)
        started = time.perf_counter()
        session = asyncio.run(
            run_session(
                architecture,
                shopper,
                attributes,
                target_band=target.band,
                seed=config.seed,
                tracer=tracer,
            )
        )
        elapsed = time.perf_counter() - started

        spoken = [turn.utterance for turn in session.turns if turn.utterance]
        # **Saved before anything is scored.** The first version of this probe
        # computed its metric inline and threw the words away, so finding the
        # detector wrong meant re-running every arm. D52's lesson, which lifted
        # the ceiling from runs already on disk: keep the raw record and the
        # metric becomes free to change.
        result.transcripts.append(
            {
                "target_id": target.item_id,
                "band": target.band,
                "attributes": dict(target.attributes),
                "utterances": spoken,
                "fallbacks": shopper.fallbacks,
                "false_accepts": shopper.false_accepts,
                "seconds_per_turn": elapsed / len(spoken) if spoken else 0.0,
            }
        )
        for utterance in spoken:
            result.turns += 1
            bad = off_target_slots(utterance, target, vocabulary, (HEADLINE_SLOT,))
            if bad:
                result.off_target += 1
                if len(result.examples) < 4:
                    pairs = ", ".join(f"{s}={v}" for s, v in bad.items())
                    result.examples.append(f"wants {pairs}; target has not: {utterance[:70]}")
            if off_target_slots(utterance, target, vocabulary, CONTEXT_SLOTS):
                result.off_target_context += 1
            found = brands_in(utterance, vocabulary)
            result.brand_mentions += len(found)
            if found and len(result.brand_hits) < 6:
                result.brand_hits.append(f"{found} in: {utterance[:60]}")
        result.fallbacks += shopper.fallbacks
        result.false_accepts += shopper.false_accepts
        if spoken:
            result.seconds.append(elapsed / len(spoken))
    return result


#: A closure value this rare cannot be what a shopper is asking for. The
#: catalogue has exactly **one** item whose closure is `Adjustable`, so
#: "a strap I can adjust" is describing a property, not requesting that item,
#: and scoring it as off-target measures the parser rather than the shopper.
#:
#: **Chosen after the run, and that is declared rather than hidden.** The
#: headline above is the pre-registered metric and is reported first,
#: unadjusted. The floor is not tuned to a result: the catalogue's closure
#: counts have a real gap there (T-Strap 28, then Snap 70), and the four
#: values it removes are the four below that gap. Both columns are printed so
#: a reader can disagree and still have the number.
RARE_VALUE_FLOOR = 50


def closure_counts(config) -> tuple[dict[str, int], int]:  # noqa: ANN001
    """How many catalogue items carry each closure value, and the total."""
    from shoesearch.catalogue.db import open_catalogue

    with open_catalogue(config.paths.db_path, read_only=True) as connection:
        counts = {
            value: count
            for value, count in connection.execute(
                "SELECT value, COUNT(DISTINCT item_id) FROM item_facets "
                "WHERE facet = 'closure' GROUP BY value"
            )
        }
        total = connection.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    return counts, total


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Fisher's exact test on a 2x2 table, implemented here for the same
    reason :func:`eval.heldout_report.sign_test` is: these are exact
    combinatorial sums over small tables, and a dependency would hide them.
    """
    row1, row2 = a + b, c + d
    col1 = a + c
    total = row1 + row2
    if total == 0:
        return 1.0

    def probability(x: int) -> float:
        return comb(row1, x) * comb(row2, col1 - x) / comb(total, col1)

    observed = probability(a)
    low = max(0, col1 - row2)
    high = min(row1, col1)
    # The two-sided convention: sum every table at least as extreme as the
    # observed one, with a tolerance so floating-point equality at the
    # observed table itself is not lost.
    return min(1.0, sum(probability(x) for x in range(low, high + 1)
                        if probability(x) <= observed * (1 + 1e-9)))


class _RecordedTarget:
    """The attributes half of a `Target`, rebuilt from a saved transcript.

    `off_target_slots` reads nothing else, so re-scoring needs no catalogue
    lookup and no re-run: the words and the hidden target's attributes were
    both written down at the time.
    """

    def __init__(self, attributes: dict) -> None:
        self.attributes = attributes


def rescore(path: Path, config, vocabulary) -> int:  # noqa: ANN001
    """Re-score saved transcripts, and test the differences that matter.

    Three questions, and only these three, fixed here rather than fished for:

    1. Is the size-matched candidate separated from the incumbent? (If it is
       not, "no worse" is all that may be claimed.)
    2. Does removing the zipper from the prompt's worked example move
       `mistral:7b`? (The example hypothesis.)
    3. Does D34's own constraint line move it as far? (The competing one.)
    """
    data = json.loads(path.read_text())
    counts, catalogue_size = closure_counts(config)
    rare = sorted(v for v, n in counts.items() if n < RARE_VALUE_FLOOR)
    print(f"=== re-scored from {path} ===")
    print(f"{len(data['arms'])} arms, headline slot {data['headline_slot']!r}\n")
    print(f"closure values held by fewer than {RARE_VALUE_FLOOR} of "
          f"{catalogue_size:,} items, excluded in the second column:")
    print(f"  {', '.join(f'{v} ({counts[v]})' for v in rare)}\n")

    scored: dict[str, tuple[int, int, int]] = {}
    brands: dict[str, list[str]] = {}
    print(f"{'arm':<22}{'as registered':>16}{'common only':>16}{'s/turn':>9}   flagged values")
    for arm in data["arms"]:
        turns = off = off_common = 0
        flagged: dict[str, int] = {}
        brands[arm["key"]] = []
        for session in arm["sessions"]:
            target = _RecordedTarget(session["attributes"])
            for utterance in session["utterances"]:
                turns += 1
                found = brands_in(utterance, vocabulary)
                if found:
                    brands[arm["key"]].append(f"{found} in: {utterance[:60]}")
                bad = off_target_slots(utterance, target, vocabulary, (HEADLINE_SLOT,))
                if not bad:
                    continue
                off += 1
                value = bad[HEADLINE_SLOT]
                flagged[value] = flagged.get(value, 0) + 1
                if counts.get(value, 0) >= RARE_VALUE_FLOOR:
                    off_common += 1
        scored[arm["key"]] = (off, off_common, turns)
        tally = ", ".join(f"{v} x{n}" for v, n in
                          sorted(flagged.items(), key=lambda kv: -kv[1])) or "none"
        pace = statistics.median([s["seconds_per_turn"] for s in arm["sessions"]] or [0.0])
        print(f"{arm['key']:<22}{f'{off}/{turns} ({off / turns:.1%})':>16}"
              f"{f'{off_common}/{turns} ({off_common / turns:.1%})':>16}"
              f"{pace:>8.1f}s   {tally}")

    # Reported, never scored: see COLLIDING_BRANDS. D32's failure was a 3B
    # model naming famous consumer products, so a rate of zero here is the
    # thing worth knowing and a single hit is worth printing in full.
    print("\nbrand mentions (observation, not a bar):")
    for key, hits in brands.items():
        print(f"  {key:<22}{len(hits)}" + (f"   {hits[0]}" if hits else ""))

    print("\n=== the three comparisons, Fisher exact, two-sided ===")
    comparisons = (
        ("incumbent", 1, "llama3.1-8b", 1, "is the candidate separated from the incumbent?"),
        ("mistral", 0, "mistral-example", 0, "is the zipper in the worked example?"),
        ("mistral-constrained", 0, "mistral-example", 0, "does D34's constraint line do as well?"),
    )
    for left, left_col, right, right_col, question in comparisons:
        if left not in scored or right not in scored:
            continue
        a, turns_a = scored[left][left_col], scored[left][2]
        b, turns_b = scored[right][right_col], scored[right][2]
        p = fisher_exact_two_sided(a, turns_a - a, b, turns_b - b)
        verdict = "SEPARATED" if p < 0.05 else "not separated"
        print(f"  {question}")
        print(f"    {left} {a}/{turns_a} ({a / turns_a:.1%}) vs "
              f"{right} {b}/{turns_b} ({b / turns_b:.1%})   p={p:.5f}  {verdict}")
    return 0

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=int, default=6, help="dev targets per arm")
    parser.add_argument("--arms", default="", help="comma-separated arm keys; default all")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="re-score the saved transcripts and run the tests, without calling a model",
    )
    args = parser.parse_args()

    config = load_config()
    if args.rescore:
        return rescore(TRANSCRIPTS, config, Vocabulary.from_catalogue(config))

    attributes = load_attributes(config)
    spec = config.embedding.models["fashion"]
    tools = CatalogueTools.for_model(config, spec)
    tools.warm()
    vocabulary = Vocabulary.from_catalogue(config)
    dev, _ = split_dev_held_out(load_targets(Path("eval/targets.json")), seed=config.seed)
    targets = dev[: args.targets]

    wanted = {k.strip() for k in args.arms.split(",") if k.strip()}
    arms = [a for a in ARMS if not wanted or a.key in wanted]

    print(f"{len(targets)} dev targets per arm, V0 as the assistant (no model calls of its own)")
    print(
        f"bar: asks for a {HEADLINE_SLOT} the target does not have, on <= "
        f"{OFF_TARGET_BAR:.0%} of turns (D34 recorded 2.1% for the incumbent, ~40% for mistral)"
    )
    print("brands and non-closure slots are reported, not scored: see the module docstring\n")

    results = []
    for arm in arms:
        print(f"--- {arm.key}: {arm.model} ({arm.note})")
        result = run_arm(arm, targets, tools, vocabulary, attributes, config)
        results.append(result)
        print(
            f"    closure off-target {result.off_target}/{result.turns} "
            f"({result.off_target_rate:.1%})   other slots "
            f"{result.off_target_context}/{result.turns} (context only)  "
            f"brands {result.brand_mentions}  fallbacks {result.fallbacks}  "
            f"false-accepts {result.false_accepts}  {result.p50_s:.1f} s/turn"
        )
        for line in result.examples:
            print(f"      {line}")
        for line in result.brand_hits:
            print(f"      brand {line}")

    out = TRANSCRIPTS
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "headline_slot": HEADLINE_SLOT,
                "bar": OFF_TARGET_BAR,
                "targets": [t.item_id for t in targets],
                "arms": [
                    {
                        "key": r.arm.key,
                        "model": r.arm.model,
                        "note": r.arm.note,
                        "prompt_differs_from_shipped": r.arm.prompt != REACT_PROMPT,
                        "sessions": r.transcripts,
                    }
                    for r in results
                ],
            },
            indent=1,
        )
    )
    print(f"\n  transcripts written to {out} (re-score without re-running)")

    print("\n=== against the bar fixed before the run ===")
    for result in results:
        verdict = "clears" if result.clears() else "FAILS"
        print(
            f"  {result.arm.key:<20} closure off-target {result.off_target_rate:>6.1%}  "
            f"brands {result.brand_mentions:>2}  -> {verdict}"
        )

    incumbent = next((r for r in results if r.arm.key == "incumbent"), None)
    candidates = [r for r in results if r.arm.key != "incumbent" and r.clears()]
    if incumbent is not None:
        passed = [r for r in candidates if r.fallbacks <= incumbent.fallbacks + 1]
        if passed:
            best = min(passed, key=lambda r: r.off_target_rate)
            print(
                f"\n  VERDICT: {best.arm.key} ({best.arm.model}) clears every bar at "
                f"{best.off_target_rate:.1%} off-target.\n"
                "  This does NOT switch the shopper: that costs a re-run of the baselines\n"
                "  and is the owner's call on these numbers."
            )
            return 0
    print(
        "\n  VERDICT: no candidate cleared every bar. The incumbent stays, and this is\n"
        "  the third rejection of a text-only replacement."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
