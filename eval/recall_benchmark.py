"""The M1 go/no-go: text-to-image recall@k, fashion CLIP versus generic.

Runs both checkpoints over both query sets (D15) and prints a report plus the
pass/fail against the bar that was fixed before any numbers existed.

Usage::

    uv run python eval/recall_benchmark.py
    uv run python eval/recall_benchmark.py --queries 200 --out eval/runs/m1.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval.metrics import (  # noqa: E402
    RecallReport,
    hit_at_k,
    precision_at_k,
    rank_of,
    reciprocal_rank,
    summarise,
)
from eval.query_sets import (  # noqa: E402
    ItemAttributes,
    Query,
    build_templated,
    catalogue_size,
    load_attributes,
    load_handwritten,
)
from shoesearch.config import Config, ModelSpec, load_config  # noqa: E402
from shoesearch.retrieval.search import ImageIndex, TextToImageSearcher  # noqa: E402

#: The bar, agreed before the numbers existed (D15).
PASS_BAR = {
    "attribute_precision_at_10": 0.70,
    "recall_at_50": 0.60,
}

HANDWRITTEN_PATH = Path(__file__).resolve().parent / "handwritten_queries.json"


def evaluate(
    spec: ModelSpec,
    config: Config,
    queries: list[Query],
    attributes: dict[str, ItemAttributes],
    query_set: str,
    top_k: int = 50,
) -> RecallReport:
    index = ImageIndex.for_model(config, spec)
    searcher = TextToImageSearcher(index, spec, config)

    ks = sorted(config.retrieval.recall_ks)
    hits: dict[int, list[float]] = {k: [] for k in ks}
    precisions: dict[int, list[float]] = {10: []}
    per_slot: dict[str, list[float]] = defaultdict(list)
    reciprocal_ranks: list[float] = []
    ranks: list[int | None] = []

    # One encoder pass for the whole set, then one search per query.
    vectors = searcher.embed_queries([q.text for q in queries])

    for position, query in enumerate(queries):
        result = index.search_vector(
            vectors[position : position + 1], top_k=max(top_k, max(ks)), strategy="text_to_image"
        )
        ranked = result.item_ids

        if query.target_id is not None:
            for k in ks:
                hits[k].append(float(hit_at_k(ranked, query.target_id, k)))
            reciprocal_ranks.append(reciprocal_rank(ranked, query.target_id))
            ranks.append(rank_of(ranked, query.target_id))

        def relevant(item_id: str, _query: Query = query) -> bool:
            item = attributes.get(item_id)
            return item is not None and item.satisfies_all(_query.constraints)

        precisions[10].append(precision_at_k(ranked, 10, relevant))

        for slot, wanted in query.constraints.items():
            satisfied = [
                float(attributes[i].satisfies(slot, wanted)) for i in ranked[:10] if i in attributes
            ]
            if satisfied:
                per_slot[slot].append(sum(satisfied) / len(satisfied))

    if queries and queries[0].target_id is None:
        hits = {}  # exact-item recall is undefined without a target

    report = summarise(
        model=spec.label,
        query_set=query_set,
        hits=hits,
        precisions=precisions,
        reciprocal_ranks=reciprocal_ranks,
        ranks=ranks,
        per_slot=per_slot,
        seed=config.seed,
    )
    report.queries = len(queries)
    return report


def verdict(reports: list[RecallReport], fashion_label: str, baseline_label: str) -> dict:
    """Apply the D15 bar. Stated plainly, pass or fail."""

    def find(label: str, query_set: str) -> RecallReport | None:
        return next((r for r in reports if r.model == label and r.query_set == query_set), None)

    fashion = find(fashion_label, "templated")
    baseline = find(baseline_label, "templated")
    fashion_hand = find(fashion_label, "handwritten")
    if fashion is None or baseline is None:
        return {"verdict": "incomplete"}

    precision = fashion.precision.get(10)
    recall50 = fashion.recall.get(50)
    checks = {
        "attribute_precision_at_10_ge_0.70": (
            precision is not None and precision.mean >= PASS_BAR["attribute_precision_at_10"]
        ),
        "recall_at_50_ge_0.60": (
            recall50 is not None and recall50.mean >= PASS_BAR["recall_at_50"]
        ),
        "fashion_beats_baseline_recall_at_10": (
            fashion.recall.get(10) is not None
            and baseline.recall.get(10) is not None
            and fashion.recall[10].mean > baseline.recall[10].mean
        ),
    }
    if fashion_hand is not None and fashion_hand.precision.get(10) is not None:
        checks["handwritten_precision_at_10_ge_0.70"] = (
            fashion_hand.precision[10].mean >= PASS_BAR["attribute_precision_at_10"]
        )

    intervals_overlap = None
    if fashion.recall.get(10) and baseline.recall.get(10):
        intervals_overlap = fashion.recall[10].low <= baseline.recall[10].high

    return {
        "checks": checks,
        "passed": all(checks.values()),
        "fashion_vs_baseline_intervals_overlap_at_10": intervals_overlap,
    }


def print_report(report: RecallReport) -> None:
    print(f"\n  {report.model}  [{report.query_set}, {report.queries} queries]")
    if report.recall:
        for k, interval in sorted(report.recall.items()):
            print(f"    exact-item recall@{k:<3} {interval}")
        print(f"    MRR                  {report.mrr}")
        print(f"    median rank of target {report.median_rank}")
    for k, interval in sorted(report.precision.items()):
        print(f"    attr precision@{k:<5} {interval}")
    if report.per_slot_precision:
        slots = "  ".join(f"{s}={v:.2f}" for s, v in sorted(report.per_slot_precision.items()))
        print(f"    per-slot@10: {slots}")


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    parser = argparse.ArgumentParser(description="M1 go/no-go retrieval benchmark")
    parser.add_argument("--queries", type=int, default=500, help="templated queries to sample")
    parser.add_argument("--out", type=Path, default=None, help="write the full report as JSON")
    args = parser.parse_args(argv)

    attributes = load_attributes(config)
    templated = build_templated(config, attributes, count=args.queries)
    handwritten = load_handwritten(HANDWRITTEN_PATH)

    print(f"catalogue: {catalogue_size(config)} items")
    print(f"query sets: {len(templated)} templated, {len(handwritten)} handwritten")
    print(f"example templated query: {templated[0].text!r}")

    reports: list[RecallReport] = []
    for key in sorted(config.embedding.models):
        spec = config.embedding.models[key]
        for name, queries in (("templated", templated), ("handwritten", handwritten)):
            report = evaluate(spec, config, queries, attributes, name)
            reports.append(report)
            print_report(report)

    outcome = verdict(
        reports,
        config.embedding.models["fashion"].label,
        config.embedding.models["baseline"].label,
    )
    print("\n--- D15 go/no-go ---")
    for check, passed in outcome.get("checks", {}).items():
        print(f"  {'PASS' if passed else 'FAIL'}  {check}")
    print(f"  verdict: {'GO' if outcome.get('passed') else 'NO-GO'}")
    if outcome.get("fashion_vs_baseline_intervals_overlap_at_10"):
        print("  note: the two models' recall@10 intervals overlap; treat the gap as unproven")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                    "catalogue_size": catalogue_size(config),
                    "seed": config.seed,
                    "templated_queries": len(templated),
                    "handwritten_queries": len(handwritten),
                    "reports": [r.as_dict() for r in reports],
                    "verdict": outcome,
                },
                indent=2,
            )
        )
        print(f"  written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
