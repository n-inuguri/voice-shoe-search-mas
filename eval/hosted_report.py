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
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from eval.metrics import best_turn_precision  # noqa: E402
from eval.query_sets import load_attributes  # noqa: E402
from shoesearch.config import load_config  # noqa: E402

HOSTED = "eval/runs/hosted-sonnet-5-5.json"
PARITY = ("V1-full", "V2-full", "V3")
METRICS = (("1", "satisfied@1"), ("5", "satisfied@5"), ("prec", "constraint precision@5"))
REFINEMENT = ("search_composed", "search_rewritten", "search_relevance")
HOSTED_SEED = 17
ATTRS = load_attributes(load_config())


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
                s.get("target_constraints") or {}, ATTRS, 5)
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


def main() -> int:
    if not (ROOT / HOSTED).exists():
        print(f"no hosted arm on disk yet ({HOSTED})")
        return 1
    hosted, local = run(HOSTED), {}
    for v in PARITY:
        path = ROOT / f"eval/runs/heldout-{v}.json"
        if path.exists():
            local.setdefault("sessions", []).extend(json.loads(path.read_text())["sessions"])

    cfg = hosted["config"]
    arm = cfg["hosted"]
    print("=== hosted reference arm ===\n")
    print(f"  thinker      {arm['model']} via OpenRouter")
    print(f"  provider     {', '.join(arm['providers'] or ['UNPINNED'])}  "
          f"served {cfg['providers_seen']}")
    print(f"  talker       {arm['talker_model']}   shopper {cfg['shopper_model']} (local)")
    print(f"  split        {cfg['split']}, {cfg['seeds_per_target']} seed(s), menu "
          f"{cfg['menu']}")
    print(f"  spend        ${cfg['spend_usd']:.4f}")
    print(f"  sampling     temperature={arm['temperature']}   reasoning={arm['reasoning']}")
    print("\n  The local arm runs temperature=0 and thinking off, deliberately, so a\n"
          "  variant answers the same way twice. This endpoint accepts neither: it\n"
          "  rejects temperature, and rejects reasoning being disabled at all. The\n"
          "  hosted arm therefore misses the local measurement configuration on two\n"
          "  axes. Recorded rather than retuned, as D24 was.\n")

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
