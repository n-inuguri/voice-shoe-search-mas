"""Tune and report S1's alpha (D5): ``normalize(e_img(base) + alpha * e_txt(feedback))``.

Alpha is swept on the dev split and reported once on the held-out split, so
the number that goes in the write-up is not the number alpha was chosen on.

Four metrics, because no single one separates the failure modes:

* **cons@10** -- what fraction of the top 10 satisfy the *whole* refined
  request: the base item's unchanged attributes **and** the requested new one.
  This is the headline, the tuning metric, and the only one with an interior
  optimum. Both degenerate cases fail it for opposite reasons.
* **new@10** -- do the results carry the attribute the shopper *asked for*?
  This is "did the feedback do anything at all". Maximised by ignoring the
  base item entirely, so it is diagnostic, never a target.
* **old@10** -- do the results still carry the attribute the shopper asked to
  move *away from*? A strategy can score well on ``new`` and still be wrong if
  it is simply adding, not replacing. Shoes are multi-valued (a boot can be
  leather *and* suede), so the two are genuinely independent.
* **recall@k** -- did the one known-correct shoe come back? Reported against
  the oracle ceiling, but not tuned on: a median of 49 items satisfy a refined
  query equally, so this is largely a measure of near-duplicate density (D17).

Two degenerate cases bracket the sweep, and S1 is only interesting if it beats
both:

* **alpha = 0**, pure image-to-image: the feedback is ignored. By construction
  this returns shoes that agree with the base on the attribute being changed,
  so it should score near zero on ``new`` and near one on ``old``.
* **text-only**, the feedback embedded and searched alone: the base item is
  ignored, so "but in suede" is searched with no idea what kind of shoe. The
  stronger text baseline -- rewriting base attributes plus feedback into a
  full description -- is S2's job, not this file's.

Usage::

    uv run python eval/alpha_sweep.py
    uv run python eval/alpha_sweep.py --pairs 400 --out eval/runs/s1-alpha.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT), str(_ROOT / "src")]

from eval.composed_queries import (  # noqa: E402
    ComposedEvalQuery,
    build_composed,
    split_dev_held_out,
)
from eval.metrics import bootstrap_ci, hit_at_k  # noqa: E402
from eval.query_sets import ConstraintIndex, ItemAttributes, load_attributes  # noqa: E402
from shoesearch.config import Config, ModelSpec, load_config  # noqa: E402
from shoesearch.retrieval.compose import ComposedSearcher, compose_s1  # noqa: E402
from shoesearch.retrieval.search import ImageIndex  # noqa: E402

#: Swept on dev. The range runs to 100 deliberately. The first version of this
#: sweep stopped at 3.0 and concluded S1 did nothing, because every metric was
#: still moving at the top of the grid -- a truncated sweep, not a result. At
#: alpha >= 40 the base image term is numerically irrelevant and the row
#: reproduces the text-only baseline, which is the check that the range is now
#: wide enough to contain the optimum rather than merely end past it.
ALPHA_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0, 20.0, 40.0, 100.0)

#: Alpha is chosen on this, then everything else is reported at that alpha.
#:
#: Changed from ``recall_at_10`` after the first run, for two stated reasons
#: rather than because it gave a better number:
#:
#: 1. **Variance.** Exact-item recall@10 over 160 dev pairs rests on about 8
#:    successes, so neighbouring alphas differ by one query. It is noise, and
#:    tuning on it picked alpha=0.1 -- indistinguishable from ignoring the
#:    feedback. ``constraints_at_10`` averages 1,600 item judgements.
#: 2. **It is the question being asked.** D17 already concluded that absolute
#:    exact-item recall on this catalogue measures near-duplicate density, not
#:    ranking: a median of 49 items satisfy a refined query equally. Whether
#:    the top 10 satisfy what the shopper asked for is the thing a shopper
#:    would notice, and it is the only metric with an interior optimum.
#:
#: Exact-item recall is still reported at every k, against its oracle ceiling.
TUNING_METRIC = "constraints_at_10"


def score_queries(
    queries: Sequence[ComposedEvalQuery],
    ranked_lists: Sequence[list[str]],
    attributes: dict[str, ItemAttributes],
    ks: Sequence[int],
) -> dict[str, list[float]]:
    """Per-query metric values, so they can be bootstrapped or averaged."""
    out: dict[str, list[float]] = {f"recall_at_{k}": [] for k in ks}
    out["new_at_10"] = []
    out["old_at_10"] = []
    out["constraints_at_10"] = []
    out["clean_at_10"] = []

    for query, ranked in zip(queries, ranked_lists, strict=True):
        for k in ks:
            out[f"recall_at_{k}"].append(float(hit_at_k(ranked, query.target_id, k)))

        top = [attributes[i] for i in ranked[:10] if i in attributes]
        if top:
            out["new_at_10"].append(
                sum(float(i.satisfies(query.changed_slot, query.changed_to)) for i in top)
                / len(top)
            )
            out["old_at_10"].append(
                sum(float(i.satisfies(query.changed_slot, query.changed_from)) for i in top)
                / len(top)
            )
            out["constraints_at_10"].append(
                sum(float(i.satisfies_all(query.constraints)) for i in top) / len(top)
            )
            # cons@10 with absence required. It asks whether a shoe has
            # everything wanted and never whether it still carries what the
            # shopper asked to be rid of, because a Zappos shoe can list
            # Pull-on *and* Zip -- so the headline four strategies were
            # compared on is blind to negation, the one thing a negative
            # term exists to do (D45). Reported beside it from here on.
            out["clean_at_10"].append(
                sum(
                    float(
                        i.satisfies_all(query.constraints)
                        and not i.satisfies(query.changed_slot, query.changed_from)
                    )
                    for i in top
                )
                / len(top)
            )
    return out


def run_alphas(
    index: ImageIndex,
    searcher: ComposedSearcher,
    queries: Sequence[ComposedEvalQuery],
    attributes: dict[str, ItemAttributes],
    alphas: Sequence[float],
    ks: Sequence[int],
) -> dict[float, dict[str, list[float]]]:
    """Sweep alpha, embedding the feedback text exactly once."""
    feedback = searcher.embed_feedback([q.feedback for q in queries])
    base = np.stack([index.vector_for(q.base_item_id) for q in queries])
    depth = max(ks)

    results: dict[float, dict[str, list[float]]] = {}
    for alpha in alphas:
        ranked_lists = [
            index.search_vector(
                compose_s1(base[i], feedback[i], alpha),
                top_k=depth,
                exclude=(query.base_item_id,),
                strategy="s1_composition",
            ).item_ids
            for i, query in enumerate(queries)
        ]
        results[alpha] = score_queries(queries, ranked_lists, attributes, ks)
    return results


def run_text_only(
    index: ImageIndex,
    searcher: ComposedSearcher,
    queries: Sequence[ComposedEvalQuery],
    attributes: dict[str, ItemAttributes],
    ks: Sequence[int],
) -> dict[str, list[float]]:
    """The other degenerate case: the feedback searched with no base item."""
    feedback = searcher.embed_feedback([q.feedback for q in queries])
    depth = max(ks)
    ranked_lists = [
        index.search_vector(
            feedback[i], top_k=depth, exclude=(query.base_item_id,), strategy="text_only"
        ).item_ids
        for i, query in enumerate(queries)
    ]
    return score_queries(queries, ranked_lists, attributes, ks)


def oracle_ceilings(
    queries: Sequence[ComposedEvalQuery],
    constraints_index: ConstraintIndex,
    ks: Sequence[int],
) -> dict[str, float]:
    """What a perfect attribute matcher could score on this set."""
    sizes = [constraints_index.matching_size(q.constraints) for q in queries]
    out = {
        f"recall_at_{k}": statistics.mean(
            constraints_index.oracle_recall_at(q.constraints, k) for q in queries
        )
        for k in ks
    }
    out["median_matching_items"] = statistics.median(sizes)
    return out


def evaluate_model(
    spec: ModelSpec,
    config: Config,
    dev: Sequence[ComposedEvalQuery],
    held_out: Sequence[ComposedEvalQuery],
    attributes: dict[str, ItemAttributes],
    constraints_index: ConstraintIndex,
) -> dict:
    index = ImageIndex.for_model(config, spec)
    searcher = ComposedSearcher(index, spec, config)
    ks = sorted(config.retrieval.recall_ks)

    print(f"\n=== {spec.label} ===")
    print(f"  sweeping alpha on {len(dev)} dev pairs")

    dev_results = run_alphas(index, searcher, dev, attributes, ALPHA_GRID, ks)
    dev_means = {
        alpha: {name: statistics.mean(values) if values else 0.0 for name, values in scores.items()}
        for alpha, scores in dev_results.items()
    }

    header = (
        f"    {'alpha':>6}  {'r@10':>6} {'r@50':>6}  {'new@10':>7} {'old@10':>7} {'cons@10':>8}"
    )
    print(header + f"   <- tuned on {TUNING_METRIC}")
    best_dev = max((a for a in ALPHA_GRID if a > 0.0), key=lambda a: dev_means[a][TUNING_METRIC])
    for alpha in ALPHA_GRID:
        m = dev_means[alpha]
        marker = "  <- image only" if alpha == 0.0 else ("  <- best" if alpha == best_dev else "")
        print(
            f"    {alpha:>6.2f}  {m['recall_at_10']:>6.3f}"
            f" {m['recall_at_50']:>6.3f}  {m['new_at_10']:>7.3f} {m['old_at_10']:>7.3f}"
            f" {m['constraints_at_10']:>8.3f}{marker}"
        )

    text_only_dev = run_text_only(index, searcher, dev, attributes, ks)
    t = {name: statistics.mean(v) if v else 0.0 for name, v in text_only_dev.items()}
    print(
        f"    {'text':>6}  {t['recall_at_10']:>6.3f}"
        f" {t['recall_at_50']:>6.3f}  {t['new_at_10']:>7.3f} {t['old_at_10']:>7.3f}"
        f" {t['constraints_at_10']:>8.3f}  <- feedback only"
    )

    # Tune on dev, excluding alpha=0: it is the baseline, not a candidate.
    best_alpha = best_dev
    print(f"  best alpha on dev by {TUNING_METRIC}: {best_alpha}")

    # Report once on held-out, at the alpha dev chose.
    held_scores = run_alphas(index, searcher, held_out, attributes, [best_alpha, 0.0], ks)
    held_text = run_text_only(index, searcher, held_out, attributes, ks)
    ceilings = oracle_ceilings(held_out, constraints_index, ks)

    chosen = held_scores[best_alpha]
    image_only = held_scores[0.0]
    print(f"\n  held-out ({len(held_out)} pairs), alpha={best_alpha}:")
    print(f"    median items satisfying the refined query: {ceilings['median_matching_items']:.0f}")
    for k in ks:
        interval = bootstrap_ci(chosen[f"recall_at_{k}"], seed=config.seed)
        ceiling = ceilings[f"recall_at_{k}"]
        share = f"{interval.mean / ceiling:.1%} of ceiling" if ceiling else "n/a"
        print(
            f"    recall@{k:<3} {interval}   (ceiling {ceiling:.3f}, {share};"
            f" image-only {statistics.mean(image_only[f'recall_at_{k}']):.3f})"
        )
    for name in ("new_at_10", "old_at_10", "constraints_at_10"):
        interval = bootstrap_ci(chosen[name], seed=config.seed)
        print(
            f"    {name:<18} {interval}   (image-only"
            f" {statistics.mean(image_only[name]):.3f}, text-only"
            f" {statistics.mean(held_text[name]):.3f})"
        )

    return {
        "model": spec.label,
        "best_alpha": best_alpha,
        "tuning_metric": TUNING_METRIC,
        "dev_pairs": len(dev),
        "held_out_pairs": len(held_out),
        "dev_sweep": {str(a): dev_means[a] for a in ALPHA_GRID},
        "dev_text_only": t,
        "held_out": {
            "alpha": best_alpha,
            "s1": {
                name: {"mean": ci.mean, "low": ci.low, "high": ci.high}
                for name, ci in (
                    (name, bootstrap_ci(values, seed=config.seed))
                    for name, values in chosen.items()
                )
            },
            "image_only": {n: statistics.mean(v) if v else 0.0 for n, v in image_only.items()},
            "text_only": {n: statistics.mean(v) if v else 0.0 for n, v in held_text.items()},
            "oracle": ceilings,
        },
    }


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    parser = argparse.ArgumentParser(description="S1 composition alpha sweep")
    parser.add_argument("--pairs", type=int, default=400, help="composed pairs to mine")
    parser.add_argument("--out", type=Path, default=None, help="write the full report as JSON")
    args = parser.parse_args(argv)

    attributes = load_attributes(config)
    constraints_index = ConstraintIndex(attributes)
    queries = build_composed(attributes, count=args.pairs, seed=config.seed)
    dev, held_out = split_dev_held_out(queries, seed=config.seed)

    print(f"composed pairs: {len(queries)}  ({len(dev)} dev, {len(held_out)} held out)")
    print(f"example: base {queries[0].base_item_id} + {queries[0].feedback!r}")

    reports = [
        evaluate_model(
            config.embedding.models[key], config, dev, held_out, attributes, constraints_index
        )
        for key in sorted(config.embedding.models)
    ]

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                    "seed": config.seed,
                    "alpha_grid": list(ALPHA_GRID),
                    "pairs": len(queries),
                    "reports": reports,
                },
                indent=2,
            )
        )
        print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
