"""The held-out evaluation: 40 targets, 3 seeds, six variants, zero dev overlap.

Re-runs D40's gate, which M2 could not decide because ``satisfied@5`` was
pinned at 1.000 on two of three dev bands. The gate is as it was fixed in
writing: a multi-agent variant must beat V1 at p < 0.05 under tool parity
(D42), so the arms are V1-full, V2-full and V3, all holding the same menu.
"""

from __future__ import annotations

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

VARIANTS = ("V0", "V1", "V4", "V1-full", "V2-full", "V3")
PARITY = ("V1-full", "V2-full", "V3")
METRICS = (("1", "satisfied@1"), ("5", "satisfied@5"), ("prec", "constraint precision@5"))

@lru_cache(maxsize=1)
def attrs():
    """The catalogue's attribute rows, loaded on first use.

    Deliberately not a module-level constant. Importing this module must not
    need ``data/``, which is gitignored, or a fresh clone cannot so much as
    collect its tests.
    """
    return load_attributes(load_config())


def interval(stat: dict) -> str:
    """``mean [low, high]`` as the aggregates block records it."""
    return f"{stat['mean']:.3f} [{stat['low']:.3f},{stat['high']:.3f}]"


def sessions(variant):
    return json.loads((ROOT / f"eval/runs/heldout-{variant}.json").read_text())["sessions"]


def score(variant, field):
    out = {}
    for s in sessions(variant):
        key = (s["target_id"], s["seed"])
        if field == "prec":
            p = best_turn_precision(
                [t.get("shown") or [] for t in s["turns"]],
                s.get("target_constraints") or {}, attrs(), 5)
            if p is None:
                continue
            out[key] = p
        else:
            out[key] = 1.0 if (s.get("satisfied_at") or {}).get(field) else 0.0
    return out


def paired(a, b, seed=17, resamples=2000):
    keys = sorted(set(a) & set(b))
    diffs = [a[k] - b[k] for k in keys]
    rng = np.random.default_rng(seed)
    x = np.asarray(diffs, dtype=np.float64)
    draws = rng.choice(x, size=(resamples, len(x)), replace=True).mean(axis=1)
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    return len(keys), float(x.mean()), float(np.quantile(draws, 0.025)), \
        float(np.quantile(draws, 0.975)), wins, losses


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial on discordant pairs only."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main() -> int:
    print("=== held-out: 40 targets x 3 seeds, no dev overlap ===\n")
    print(f"{'variant':<9}{'n':>5}{'satisfied@1':>22}{'satisfied@5':>22}"
          f"{'prec@5':>8}{'calls':>7}{'mean ms':>9}")
    for v in VARIANTS:
        rows = sessions(v)
        agg = [a for a in json.loads((ROOT / f"eval/runs/heldout-{v}.json").read_text())
               ["aggregates"] if a["band"] == "all"][0]
        prec = statistics.mean(score(v, "prec").values())
        lat = statistics.mean(t["time_to_results"] for s in rows for t in s["turns"]) * 1000
        cells = [interval(agg["satisfied_at"][at]) for at in ("1", "5")]
        # V4 owned no ``router`` attribute when these runs were written, so the
        # harness filled its cost with 0. V0 genuinely makes no model call and
        # its 0 is a measurement; V4's is a gap, and printing it as a figure
        # would be quoting an artefact of the accounting (D59).
        calls = "n/a" if v == "V4" else f"{agg['mean_model_calls']:.1f}"
        print(f"{v:<9}{len(rows):>5}{cells[0]:>22}{cells[1]:>22}"
              f"{prec:>8.3f}{calls:>7}{lat:>9.1f}")

    print("\n  V4 calls read n/a: the run files predate the fix that lets V4 report its\n"
          "  branches' spend, so its stored 0 is an accounting gap (D59). Latency is real.")

    print("\n=== D40's gate, re-run under tool parity (D42) ===")
    print("The gate as fixed in writing: a multi-agent variant must beat V1 at p < 0.05.\n")
    for field, label in METRICS:
        base = score("V1-full", field)
        print(f"  {label}")
        for v in ("V2-full", "V3"):
            n, d, lo, hi, w, ls = paired(score(v, field), base)
            p = sign_test(w, ls)
            flag = "BEATS V1" if p < 0.05 and d > 0 else ""
            print(f"    {v:<9} - V1-full  n={n:<4} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                  f"   {w}-{ls} paired   p={p:.4f}   {flag}")
        print()

    print("=== the product comparison ===\n")
    for field, label in METRICS:
        print(f"  {label}")
        for left, right in (("V1", "V0"), ("V4", "V0"), ("V4", "V1"), ("V1-full", "V1")):
            n, d, lo, hi, w, ls = paired(score(left, field), score(right, field))
            sep = "SEPARATED" if lo > 0 or hi < 0 else ""
            print(f"    {left:<8} - {right:<8} n={n:<4} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                  f"   {w}-{ls} paired   p={sign_test(w, ls):.4f}   {sep}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
