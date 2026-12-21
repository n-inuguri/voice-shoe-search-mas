"""The hosted reference arm: does the negative result survive a frontier model?

Every result in this study is a result about one 8B model on one laptop, and the
obvious objection to D57 is that the literature's positive multi-agent claims are
made with much larger models. This re-runs D40's gate, unchanged, with the thinker
hosted and everything else held fixed: same split, same targets, same seed, same
tool menu, same local shopper, same local talker.

The criterion was fixed in writing before the run, in D40's spirit: if a
multi-agent variant beats V1-full at p < 0.05 under tool parity on a model above
``qwen3:8b``, D57's verdict is model-specific and must be restated as such.

The local arm is restricted to seed 17 wherever the two are compared, because the
hosted arm ran one seed. D57's own n=120 figures stay in ``heldout_report.py``;
quoting them beside an n=40 gate would compare two different amounts of evidence
and read the difference as a finding.
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from functools import lru_cache
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from eval.metrics import best_turn_precision  # noqa: E402
from eval.query_sets import load_attributes  # noqa: E402
from shoesearch.config import load_config  # noqa: E402

#: The ladder, in size order, then the different-family spot check. Reported in
#: this order so the scaling summary reads as a curve rather than a directory
#: listing. A rung with no run file on disk is skipped and said to be skipped;
#: a *partial* file is never read, because an arm that stopped part-way has a
#: different n from the others and quoting it beside them would read the
#: difference in evidence as a difference in result.
ARMS = (
    ("qwen3-14b", "eval/runs/hosted-qwen3-14b.json"),
    ("qwen3-32b", "eval/runs/hosted-qwen3-32b.json"),
    ("qwen3-235b", "eval/runs/hosted-qwen3-235b.json"),
    ("sonnet-5-5", "eval/runs/hosted-sonnet-5-5.json"),
)
HOSTED = "eval/runs/hosted-sonnet-5-5.json"
PARITY = ("V1-full", "V2-full", "V3")
METRICS = (("1", "satisfied@1"), ("5", "satisfied@5"), ("prec", "constraint precision@5"))
REFINEMENT = ("search_composed", "search_rewritten", "search_relevance")
HOSTED_SEED = 17

@lru_cache(maxsize=1)
def attrs():
    """The catalogue's attribute rows, loaded on first use.

    Deliberately not a module-level constant. Importing this module must not
    need ``data/``, which is gitignored, or a fresh clone cannot so much as
    collect its tests.
    """
    return load_attributes(load_config())


def run(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def rows(data: dict, variant: str, seed: int | None = None) -> list[dict]:
    out = [s for s in data["sessions"] if s["architecture"] == variant]
    return [s for s in out if seed is None or s["seed"] == seed]


def score(sessions: list[dict], field: str) -> dict:
    out = {}
    for s in sessions:
        key = (s["target_id"], s["seed"])
        if field == "prec":
            value = best_turn_precision(
                [t.get("shown") or [] for t in s["turns"]],
                s.get("target_constraints") or {}, attrs(), 5)
            if value is None:
                continue
            out[key] = value
        else:
            out[key] = 1.0 if (s.get("satisfied_at") or {}).get(field) else 0.0
    return out


def paired(a: dict, b: dict, seed: int = 17, resamples: int = 2000):
    keys = sorted(set(a) & set(b))
    diffs = [a[k] - b[k] for k in keys]
    if not diffs:
        return 0, 0.0, 0.0, 0.0, 0, 0
    rng = np.random.default_rng(seed)
    data = np.asarray(diffs, dtype=np.float64)
    draws = rng.choice(data, size=(resamples, len(data)), replace=True).mean(axis=1)
    return (len(keys), float(data.mean()), float(np.quantile(draws, 0.025)),
            float(np.quantile(draws, 0.975)),
            sum(1 for d in diffs if d > 0), sum(1 for d in diffs if d < 0))


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial on discordant pairs only."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def distribution(sessions: list[dict]) -> collections.Counter:
    counts: collections.Counter = collections.Counter()
    for s in sessions:
        for t in s["turns"]:
            name = (t.get("strategy") or "").split("_", 1)[-1]
            counts[name if name.startswith("search") else "search_" + name] += 1
    return counts


def sampling_note(arm: dict) -> str:
    """What this arm asked for and what the endpoint would take.

    Written from the recorded config rather than asserted, because it differs
    per arm and a sentence true of one endpoint was quoted beside another.
    The local arm runs temperature=0 with thinking off, deliberately, so that
    a variant answers the same way twice; an arm that misses that configuration
    is not measuring the same system, and the miss is recorded rather than
    retuned, as D24 was.
    """
    misses = []
    if arm.get("temperature") is None:
        misses.append("temperature, which this endpoint rejects outright")
    reasoning = arm.get("reasoning")
    if reasoning == {"enabled": False}:
        # Asked for. Whether it was *honoured* is a separate question, and the
        # answer is in the trace: `gen_ai.usage.reasoning_tokens`. A model that
        # does not list `reasoning` among its supported parameters has the flag
        # dropped silently, so asking is not the same as getting.
        pass
    elif reasoning is None:
        misses.append("reasoning, which this endpoint will not disable")
    else:
        # Anything else is reasoning left ON at some setting, which is a miss
        # against a local arm that runs with it off. This branch did not exist
        # and the arm that needed it fell through both clauses in silence, so a
        # Sonnet arm recorded at `{'effort': 'low'}` was reported as matching on
        # an axis it missed, and the report's prose said two axes while this
        # function said one. A detector that only knows the failures it was
        # written for reads like a pass.
        setting = ", ".join(f"{k}={v}" for k, v in sorted(reasoning.items()))
        misses.append(
            f"reasoning, which this endpoint will not disable: it ran at {setting}")
    if not misses:
        return (
            "\n  Sampling matches the local measurement configuration: temperature 0\n"
            "  and reasoning disabled. Whether the endpoint honoured the reasoning\n"
            "  flag is a separate question, answered by gen_ai.usage.reasoning_tokens\n"
            "  in this arm's trace, not by the flag having been sent.\n"
        )
    return (
        "\n  This arm misses the local measurement configuration on "
        + ("one axis" if len(misses) == 1 else f"{len(misses)} axes")
        + ":\n"
        + "".join(f"    - {m}\n" for m in misses)
        + "  Recorded rather than retuned, as D24 was.\n"
    )


def gate(label: str, arm: dict, seed: int | None) -> None:
    print(f"  {label}")
    for field, metric in METRICS:
        base = score(rows(arm, "V1-full", seed), field)
        for v in ("V2-full", "V3"):
            n, d, lo, hi, w, ls = paired(score(rows(arm, v, seed), field), base)
            p = sign_test(w, ls)
            flag = "BEATS V1-full" if p < 0.05 and d > 0 else ""
            print(f"    {metric:<24} {v:<9} n={n:<4} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                  f"   {w}-{ls} paired   p={p:.4f}   {flag}")
    print()


def load_local() -> dict:
    """The local held-out baseline, restricted to the hosted seed by callers."""
    local: dict = {}
    for v in PARITY:
        path = ROOT / f"eval/runs/heldout-{v}.json"
        if path.exists():
            local.setdefault("sessions", []).extend(json.loads(path.read_text())["sessions"])
    return local


def runaway_calls(name: str, cap: int = 16384) -> tuple[int, int, int]:
    """Calls that generated until they hit the endpoint's ceiling.

    Returns (calls, at the cap, reasoning tokens). A call stopped by a token
    limit did not finish its answer, so it is a failure wearing the costume of
    a result: it is billed, it is slow, and whatever it was supposed to return
    is truncated. Counted here because one rung spent 7% of its calls this way
    and the effect reaches the mean of every per-call figure in this report.
    """
    path = ROOT / f"eval/runs/traces-hosted-{name}.jsonl"
    if not path.exists():
        return (0, 0, 0)
    calls = at_cap = reasoning = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if '"model"' not in line or "reasoning_tokens" not in line:
                continue
            attrs = json.loads(line).get("attributes", {})
            if "gen_ai.usage.reasoning_tokens" not in attrs:
                continue
            calls += 1
            at_cap += attrs.get("gen_ai.usage.output_tokens", 0) >= cap
            reasoning += attrs["gen_ai.usage.reasoning_tokens"]
    return (calls, at_cap, reasoning)


def vacuity(data: dict, a: str = "V1-full", b: str = "V2-full") -> tuple[int, int]:
    """How often two variants returned the identical page for the same target.

    M2 recorded a vacuous V1/V2 tie as an apparatus fault and the rule drawn
    from it was that a control which cannot fail is not a control. The tie can
    come back whenever the two variants' retrieval paths coincide: V2's talker
    is local and never touches retrieval, so if its reasoner makes the same
    calls as V1's, the two arms are one arm reported twice. Checked here rather
    than noticed, because the scores look like an ordinary tie either way.
    """
    left = {s["target_id"]: s for s in data["sessions"] if s["architecture"] == a}
    right = {s["target_id"]: s for s in data["sessions"] if s["architecture"] == b}
    keys = left.keys() & right.keys()
    same = 0
    for k in keys:
        x, y = left[k]["turns"], right[k]["turns"]
        if len(x) == len(y) and all(
            (i.get("shown") or []) == (j.get("shown") or []) for i, j in zip(x, y, strict=True)
        ):
            same += 1
    return same, len(keys)


def report_arm(name: str, path: str, local: dict) -> dict:
    hosted = run(path)
    cfg = hosted["config"]
    arm = cfg["hosted"]
    print(f"=== hosted arm: {name} ===\n")
    print(f"  thinker      {arm['model']} via OpenRouter")
    print(f"  provider     {', '.join(arm['providers'] or ['UNPINNED'])}  "
          f"served {cfg['providers_seen']}")
    print(f"  talker       {arm['talker_model']}   shopper {cfg['shopper_model']} (local)")
    print(f"  split        {cfg['split']}, {cfg['seeds_per_target']} seed(s), menu "
          f"{cfg['menu']}")
    print(f"  spend        ${cfg['spend_usd']:.4f}")
    calls, at_cap, reasoning = runaway_calls(name)
    if calls:
        print(f"  reasoning    {reasoning:,} tokens over {calls:,} calls"
              + ("" if reasoning else "  (zero: see the caveat below)"))
        if at_cap:
            print(f"  RUNAWAY      {at_cap} of {calls} calls ({at_cap / calls:.1%}) generated"
                  f" to the 16,384-token ceiling and were cut off mid-answer")
    print(f"  sampling     temperature={arm['temperature']}   reasoning={arm['reasoning']}")
    print(sampling_note(arm))

    print("=== per variant, hosted against local, seed 17 only ===\n")
    print(f"{'variant':<9}{'arm':<8}{'n':>4}{'sat@1':>8}{'sat@5':>8}{'prec@5':>9}"
          f"{'calls':>8}{'tokens':>9}{'mean ms':>10}")
    for v in PARITY:
        for label, data in (("hosted", hosted), ("local", local)):
            if not data:
                continue
            rs = rows(data, v, HOSTED_SEED)
            if not rs:
                continue
            s1 = statistics.mean(score(rs, "1").values())
            s5 = statistics.mean(score(rs, "5").values())
            pr = statistics.mean(score(rs, "prec").values())
            lat = statistics.mean(t["time_to_results"] for s in rs for t in s["turns"]) * 1000
            print(f"{v:<9}{label:<8}{len(rs):>4}{s1:>8.3f}{s5:>8.3f}{pr:>9.3f}"
                  f"{statistics.mean(s['model_calls'] for s in rs):>8.1f}"
                  f"{statistics.mean(s['model_tokens'] for s in rs):>9.0f}{lat:>10.1f}")
    print()

    same, pairs = vacuity(hosted)
    if pairs and same / pairs >= 0.5:
        print(f"  WARNING: V1-full and V2-full returned the IDENTICAL page on {same} of"
              f" {pairs} targets\n"
              "  on this arm, so the V2 rows below are close to vacuous: a tie between two\n"
              "  runs that did the same thing is not evidence that the architectures tie.\n"
              "  This is M2's recorded fault returning, and the rule from it stands: a\n"
              "  control that cannot fail is not a control.\n")

    print("=== the pre-registered gate, unchanged from D40 ===")
    print("A multi-agent variant must beat V1-full at p < 0.05 under tool parity.\n")
    gate(f"hosted: {arm['model']}", hosted, HOSTED_SEED)
    if local:
        gate("local: qwen3:8b, same 40 targets, same seed", local, HOSTED_SEED)

    print("=== the D49/D56 rider: does a larger model pick search_relevance on its own? ===")
    print("The menu is the shipped order in both arms. Nothing was reworded.\n")
    for v in PARITY:
        print(f"  {v}")
        for label, data in (("hosted", hosted), ("local", local)):
            if not data:
                continue
            rs = rows(data, v, HOSTED_SEED)
            if not rs:
                continue
            counts = distribution(rs)
            total = sum(counts.values())
            refine = sum(counts[t] for t in REFINEMENT)
            rel = counts["search_relevance"]
            share = f"{rel / refine:.1%}" if refine else "n/a"
            print(f"    {label:<8} turns={total:<5} refinements={refine:<5} "
                  f"search_relevance={rel:<4} ({share} of refinements)")
            print("      " + "  ".join(f"{t.removeprefix('search_')}={counts[t]}"
                                       for t in sorted(counts)))
        print()
    return {"name": name, "model": arm["model"], "data": hosted, "at_cap": at_cap,
            "calls": calls, "spend": cfg["spend_usd"]}


def scaling_summary(arms: list[dict], local: dict) -> None:
    """The curve the ladder exists to draw: does the gap move with size?

    One row per arm, plus the local 8B point on the same 40 targets and seed,
    so the question "does a bigger model change the verdict" is answered by a
    column rather than by comparing two tables by eye.
    """
    print("=== the scaling picture: V3 minus V1-full, one row per arm ===")
    print("Positive means the multi-agent variant is ahead. The gate asks whether")
    print("any row reaches p < 0.05 in that direction.\n")
    print(f"{'arm':<16}{'n':>4}{'V1 prec@5':>11}{'V3 prec@5':>11}{'delta':>9}"
          f"{'95% CI':>20}{'paired':>9}{'p':>9}{'spend':>9}")
    rows_out = []
    if local:
        rows_out.append(("local qwen3:8b", local, 0.0))
    print("  NOTE: the first row is the LOCAL 8B arm, on Ollama and this laptop's Metal.")
    print("  The hosted qwen3-8b replication control the plan specified was never run, so")
    print("  the bottom rung differs from the others in serving stack as well as size.")
    print("  Treat the 8B point as the study's baseline, not as a rung of this ladder.\n")
    rows_out.extend((a["name"], a["data"], a["spend"]) for a in arms)
    for label, data, spend in rows_out:
        base = score(rows(data, "V1-full", HOSTED_SEED), "prec")
        v3 = score(rows(data, "V3", HOSTED_SEED), "prec")
        if not base or not v3:
            print(f"{label:<16}  (no paired sessions)")
            continue
        n, d, lo, hi, w, ls = paired(v3, base)
        p = sign_test(w, ls)
        mark = "  <-- BEATS V1" if p < 0.05 and d > 0 else ""
        print(f"{label:<16}{n:>4}{statistics.mean(base.values()):>11.3f}"
              f"{statistics.mean(v3.values()):>11.3f}{d:>+9.3f}"
              f"{f'[{lo:+.3f}, {hi:+.3f}]':>20}{f'{w}-{ls}':>9}{p:>9.4f}"
              f"{f'${spend:.2f}':>9}{mark}")
    print()


def attempted(name: str) -> str:
    """Say how far an unfinished arm got, read from its partial file.

    An arm that is simply absent and an arm that was paid for, started and
    stopped are different facts, and the second one is the more useful: it
    says the rung was tried. Every number here comes off the partial file,
    so the note cannot drift from what is on disk (D53).
    """
    path = ROOT / f"eval/runs/hosted-{name}.partial.json"
    if not path.exists():
        return f"  {name}: never started"
    data = json.loads(path.read_text())
    done = data["sessions"]
    planned = data["config"]["variants"]
    finished = sorted({s["architecture"] for s in done})
    absent = [v for v in planned if v not in finished]
    spend = data["config"].get("spend_usd", 0.0)
    return (
        f"  {name}: started, stopped at {len(done)} of "
        f"{len(planned) * len({s['target_id'] for s in done})} sessions, ${spend:.4f} spent.\n"
        f"    finished: {', '.join(finished) or 'nothing'}.  "
        f"never ran: {', '.join(absent) or 'nothing'}.\n"
        f"    The ladder's row is V3 minus V1-full, so an arm missing V3 has\n"
        f"    no row to contribute, weak or otherwise."
    )


def main() -> int:
    local = load_local()
    present = [(n, p) for n, p in ARMS if (ROOT / p).exists()]
    missing = [n for n, p in ARMS if not (ROOT / p).exists()]
    if not present:
        print("no hosted arm on disk yet")
        return 1
    if missing:
        print(f"not reported, because no finished run file is on disk: {', '.join(missing)}")
        print("(a partial file is never read as a result: its n differs from the others')")
        for name in missing:
            print(attempted(name))
        print()
    arms = [report_arm(n, p, local) for n, p in present]
    scaling_summary(arms, local)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
