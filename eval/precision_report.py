"""Report constraint precision over recorded runs, and show the ceiling lift.

**The problem this exists to fix.** Every architecture comparison in M2 ran
into the same wall: ``satisfied@5`` is pinned at 1.000 on the easy and medium
bands, so the dev split cannot show a win even if one exists. D40's gate, D43's
verdict, D48's session run and D49's proposal all carry the same caveat --
*not measurable here*, which is weaker than a result and was said four times.

``success@k`` was the obvious alternative and is worse. It asks for the exact
target and floors at 0.000 to 0.050 for every architecture, because roughly 125
shoes satisfy any four-attribute description (M1's headline). So the two
metrics on the record **bracket the useful range without covering it**: one
saturates, one bottoms out.

Counting *how much* of the page satisfies the target's constraints lands
between them. It is continuous, it has headroom at both ends, and -- the part
that matters -- it is computable from runs already on disk. No re-run, no model
call, and every comparison already recorded gains resolution retroactively.

**It did not change any verdict, which is the point.** Run against the
re-validation under tool parity it confirms D43: V1 beats V0 clearly, and no
multi-agent variant separates from V1. That is the same answer with a metric
that *could* have shown otherwise, which is worth more than the same answer
from a metric that could not.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from eval.metrics import best_turn_precision, bootstrap_ci  # noqa: E402
from eval.query_sets import load_attributes  # noqa: E402
from shoesearch.config import load_config  # noqa: E402

#: The runs that make a like-for-like table: V0 and the shipped V1 from the
#: pilot, V1/V2/V3 from the re-validation where all three held the same four
#: tools (D42). Mixing menus would read a toolbox difference as an
#: architecture one, which is the mistake D42 exists to prevent.
DEFAULT_RUNS = (
    ("eval/runs/pilot-dev-negation-fixed.json", "V0"),
    ("eval/runs/reval-v1.json", "V1"),
    ("eval/runs/reval-v2.json", "V2"),
    ("eval/runs/reval-v3.json", "V3"),
)


def score_run(path: str, architecture: str, attributes, k: int) -> dict[tuple[str, int], float]:  # noqa: ANN001
    """Best-turn constraint precision per (target, seed), for pairing."""
    sessions = json.loads(Path(path).read_text())["sessions"]
    scored: dict[tuple[str, int], float] = {}
    for session in sessions:
        if session["architecture"] != architecture:
            continue
        constraints = session.get("target_constraints") or {}
        pages = [turn.get("shown") or [] for turn in session["turns"]]
        score = best_turn_precision(pages, constraints, attributes, k)
        if score is not None:
            scored[(session["target_id"], session["seed"])] = score
    return scored


def paired(a: dict, b: dict, seed: int = 17, resamples: int = 2000) -> tuple:  # noqa: ANN001
    """Paired bootstrap over per-session differences, plus a win/loss count."""
    keys = sorted(set(a) & set(b))
    diffs = [a[k] - b[k] for k in keys]
    if not diffs:
        return 0, 0.0, 0.0, 0.0, 0, 0
    rng = np.random.default_rng(seed)
    data = np.asarray(diffs, dtype=np.float64)
    draws = rng.choice(data, size=(resamples, len(data)), replace=True).mean(axis=1)
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    return (
        len(keys),
        float(data.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
        wins,
        losses,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    config = load_config()
    attributes = load_attributes(config)

    scored = {name: score_run(path, name, attributes, args.k) for path, name in DEFAULT_RUNS}

    print(f"Best-turn constraint precision@{args.k}, 95% bootstrap CI over sessions\n")
    for name, values in scored.items():
        series = list(values.values())
        interval = bootstrap_ci(series)
        pinned = sum(1 for v in series if v == 1.0)
        floored = sum(1 for v in series if v == 0.0)
        print(
            f"  {name:<4} n={len(series):<3} {interval}"
            f"   median {statistics.median(series):.3f}"
            f"   at 1.000: {pinned:<3} at 0.000: {floored}"
        )

    print("\n=== paired, same (target, seed) ===")
    for left, right in (("V1", "V0"), ("V1", "V2"), ("V1", "V3"), ("V3", "V2")):
        n, delta, low, high, wins, losses = paired(scored[left], scored[right])
        verdict = "SEPARATED" if low > 0 or high < 0 else ""
        print(
            f"  {left} - {right}: n={n:<3} {delta:+.3f} [{low:+.3f}, {high:+.3f}]"
            f"   {wins}-{losses} paired   {verdict}"
        )

    print("\n=== why this metric and not the two already on the record ===")
    print("  satisfied@5 saturates: easy and medium bands sit at 1.000, so a win there")
    print("  cannot be seen. success@k floors at 0.000 to 0.033, because ~125 shoes satisfy")
    print("  any four-attribute description. This one is continuous between them, and it")
    print("  is computed from runs already on disk -- the resolution is retroactive.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
