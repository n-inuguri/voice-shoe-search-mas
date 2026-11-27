"""Does the better tool distribution actually score better? (D49)

Pairs the shipped menu against relevance-first on (target, seed), per variant.
Arm B of the probe changes the ORDER of the tool menu and no words at all, so
a score difference here has one possible cause. Arm D, the prompt nudge, is
deliberately absent: it sends refinements to the ~485x-cost tool (D41), which
would confound a better choice with a more expensive one.
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from eval.metrics import best_turn_precision  # noqa: E402
from eval.query_sets import load_attributes  # noqa: E402
from shoesearch.config import load_config  # noqa: E402

ARMS = (("shipped", "eval/runs/d49-shipped.json"),
        ("relevance-first", "eval/runs/d49-relevance-first.json"))
VARIANTS = ("V1-full", "V3")
REFINEMENT = ("search_composed", "search_rewritten", "search_relevance")


def load(path: str) -> list[dict]:
    return json.loads((ROOT / path).read_text())["sessions"]


def distribution(sessions, variant):
    counts = collections.Counter()
    for s in sessions:
        if s["architecture"] != variant:
            continue
        for t in s["turns"]:
            name = (t.get("strategy") or "").split("_", 1)[-1]
            counts["search_" + name if not name.startswith("search") else name] += 1
    return counts


def per_session(sessions, variant, attributes, k, field):
    out = {}
    for s in sessions:
        if s["architecture"] != variant:
            continue
        key = (s["target_id"], s["seed"])
        if field == "precision":
            pages = [t.get("shown") or [] for t in s["turns"]]
            value = best_turn_precision(pages, s.get("target_constraints") or {}, attributes, k)
            if value is None:
                continue
        elif field.startswith("satisfied@"):
            # satisfied_at is {"1": bool, "5": bool, "10": bool}, not a turn index.
            at = s.get("satisfied_at") or {}
            value = 1.0 if at.get(field.split("@")[1]) else 0.0
        else:
            value = float(s.get(field) or 0)
        out[key] = value
    return out


def paired(a, b, seed=17, resamples=2000):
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


def main() -> int:
    arms = {}
    for name, path in ARMS:
        if not (ROOT / path).exists():
            print(f"  {name}: not written yet ({path})")
            continue
        arms[name] = load(path)
    attributes = load_attributes(load_config())

    print("=== tool distribution: did arm B do in a session what the probe said? ===\n")
    for variant in VARIANTS:
        print(f"  {variant}")
        for name, sessions in arms.items():
            counts = distribution(sessions, variant)
            total = sum(counts.values())
            refine = sum(counts[t] for t in REFINEMENT)
            rel = counts["search_relevance"]
            share = f"{rel / refine:.1%}" if refine else "n/a"
            print(f"    {name:<16} turns={total:<4} refinements={refine:<4} "
                  f"search_relevance={rel:<4} ({share} of refinements)")
            print("      " + "  ".join(f"{t.removeprefix('search_')}={counts[t]}"
                                       for t in sorted(counts)))
        print()

    if len(arms) < 2:
        print("Second arm still running; scores need both.")
        return 0

    print("=== does it SCORE better? relevance-first minus shipped, paired on (target, seed) ===\n")
    for variant in VARIANTS:
        print(f"  {variant}")
        for label, field in (("satisfied@1", "satisfied@1"), ("satisfied@5", "satisfied@5"),
                             ("constraint precision@5", "precision")):
            left = per_session(arms["relevance-first"], variant, attributes, 5, field)
            right = per_session(arms["shipped"], variant, attributes, 5, field)
            n, delta, low, high, wins, losses = paired(left, right)
            verdict = "SEPARATED" if low > 0 or high < 0 else "not separated"
            print(f"    {label:<24} n={n:<3} {delta:+.3f} [{low:+.3f}, {high:+.3f}]"
                  f"   {wins}-{losses} paired   {verdict}")
        print()

    print("=== what it cost ===\n")
    for variant in VARIANTS:
        print(f"  {variant}")
        for name, sessions in arms.items():
            rows = [s for s in sessions if s["architecture"] == variant]
            calls = statistics.mean(s["model_calls"] for s in rows)
            tokens = statistics.mean(s["model_tokens"] for s in rows)
            lat = statistics.mean(t["time_to_results"] for s in rows for t in s["turns"])
            print(f"    {name:<16} {calls:5.1f} calls/session  {tokens:7.0f} tokens  "
                  f"{lat * 1000:7.1f} ms mean turn")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
