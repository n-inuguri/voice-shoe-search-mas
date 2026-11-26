"""Does a negative term rescue what S1 and S2 could not do? (S3, offline)

S1 adds a feedback vector to an image vector; S2 writes a description and
searches for it. Both failed on the same axis: **neither can express absence.**
A CLIP text encoder has no syntax for "without", so deleting the word does not
delete the shoes (D41), and V0 hit the same wall at the slot layer (D31).

Rocchio is the one strategy of the three with an explicit subtraction::

    q' = alpha * q + beta * centroid(liked) - gamma * centroid(disliked)

so it is worth one measurement before S3 is dropped. This probe runs it
offline on the pairs S1 and S2 were measured on, scored by the same function,
so the numbers are directly comparable to everything already on the record.

**The labels are an oracle, deliberately.** A real session would learn which
shoes the shopper rejected from what they said; here the attribute store is
asked directly which of the ten still carry the value the shopper is moving
away from. That is more accurate than a shopper glancing at a photo, and it is
the point: this is the *best case* for the mechanism. If Rocchio cannot win
with perfect labels, the mechanism is dead and no amount of feedback-capture
work would have rescued it. If it does win, feedback capture becomes worth
building and this number is the ceiling it would be chasing.

Five arms, all on the same round-one S1 ranking:

* **s1** -- round one, the reference.
* **s1_backfill** -- the cheap alternative to vector arithmetic: drop the
  disliked shoes from the ten shown and slide the next ones up from the same
  ranking. If Rocchio cannot beat drop-and-slide, the arithmetic adds nothing.
* **s3_neg** -- subtract the disliked centroid, search again.
* **s3_neg_excl** -- the same, with the rejected shoes excluded from the
  result, which is what a product would do. Separates "the vector moved away"
  from "we hid them".
* **s3_rocchio** -- the full form, with a positive term as well. Its liked
  labels are a second oracle and a stronger signal than any real shopper
  gives, so it is an upper bound on an upper bound.

gamma and beta are tuned on dev and reported on held-out, the way alpha was,
because a free parameter chosen badly would make this an unfair test of the
mechanism rather than a test of it at all.

Usage::

    uv run python eval/rocchio_probe.py
    uv run python eval/rocchio_probe.py --out eval/runs/s3-rocchio.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.alpha_sweep import score_queries  # noqa: E402
from eval.composed_queries import (  # noqa: E402
    ComposedEvalQuery,
    build_composed,
    split_dev_held_out,
)
from eval.metrics import bootstrap_ci  # noqa: E402
from eval.query_sets import ItemAttributes, load_attributes  # noqa: E402
from eval.strategy_compare import paired_difference  # noqa: E402
from shoesearch.agents.v0_pipeline import Vocabulary, extract_slots  # noqa: E402
from shoesearch.config import Config, load_config  # noqa: E402
from shoesearch.retrieval.compose import ComposedSearcher, compose_s1  # noqa: E402
from shoesearch.retrieval.search import ImageIndex  # noqa: E402

HEADLINE = "constraints_at_10"

#: How many shoes the shopper is taken to have looked at and judged. The grid
#: shows ten, so labelling more would be an oracle the product could not have.
SHOWN = 10


def unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("Rocchio cancelled to a zero vector")
    return (vector / norm).astype(np.float32)


def label(
    query: ComposedEvalQuery, shown: Sequence[str], attributes: dict[str, ItemAttributes]
) -> tuple[list[str], list[str]]:
    """Which of the shown shoes the shopper would reject, and which they would keep.

    Rejected means it still carries the value being moved away from: the
    shopper asked for a zipper and this one is still pull-on. Kept means it
    has the value asked for. A shoe can be neither -- the slot may be blank --
    and those are left out of both centroids rather than guessed at.
    """
    disliked, liked = [], []
    for item_id in shown:
        item = attributes.get(item_id)
        if item is None:
            continue
        if item.satisfies(query.changed_slot, query.changed_from):
            disliked.append(item_id)
        elif item.satisfies(query.changed_slot, query.changed_to):
            liked.append(item_id)
    return disliked, liked


def label_from_parse(
    query: ComposedEvalQuery,
    shown: Sequence[str],
    attributes: dict[str, ItemAttributes],
    vocabulary: Vocabulary,
    sharp: bool = False,
) -> tuple[list[str], list[str], bool]:
    """Labels a live turn could actually produce, with no shopper input.

    This is the correction to how the first run of this probe was described.
    The oracle was only ever needed for the *hidden target*; the labels are
    not an oracle at all. At serve time the system knows what it just showed
    and it knows its own catalogue, so once the request is parsed into a slot
    and a value it can say which of the ten satisfy it. The shopper is not
    asked anything.

    Two differences from the oracle version, both of which make this harder:
    the slot and value come from V0's rule parser rather than from the mined
    pair, so a misparse propagates; and *disliked* is everything that fails
    the request rather than only what carries the old value, which sweeps in
    shoes whose slot is simply blank.

    Returns the two label sets and whether the parse found the right slot.
    """
    slots = extract_slots(query.feedback, vocabulary).filled()
    if not slots:
        return [], [], False
    correct = query.changed_slot in slots

    # The sharp negative rule. At serve time the value being moved away from
    # is not unknown: it is whatever the *base item* has in the slot the
    # shopper just asked to change. "That one, but with a zipper" makes the
    # base item's closure the thing to push away from. Nobody is asked, and
    # it is a far narrower set than "everything that fails the request",
    # which sweeps in every shoe whose slot is merely blank.
    base = attributes.get(query.base_item_id)
    old = {slot: base.values_for(slot) for slot in slots} if base else {}

    liked, disliked = [], []
    for item_id in shown:
        item = attributes.get(item_id)
        if item is None:
            continue
        if all(item.satisfies(slot, [value]) for slot, value in slots.items()):
            liked.append(item_id)
        elif sharp:
            if any(values and item.satisfies(slot, values) for slot, values in old.items()):
                disliked.append(item_id)
        else:
            disliked.append(item_id)
    return liked, disliked, correct


def round_one(
    index: ImageIndex,
    composed: ComposedSearcher,
    queries: Sequence[ComposedEvalQuery],
    alpha: float,
    depth: int,
) -> tuple[list[np.ndarray], list[list[str]]]:
    """S1 once, keeping the query vector so round two can start from it."""
    feedback = composed.embed_feedback([q.feedback for q in queries])
    vectors, ranked = [], []
    for i, query in enumerate(queries):
        vector = compose_s1(index.vector_for(query.base_item_id), feedback[i], alpha)
        vectors.append(vector)
        ranked.append(
            index.search_vector(
                vector, top_k=depth, exclude=(query.base_item_id,), strategy="s1_composition"
            ).item_ids
        )
    return vectors, ranked


def rocchio(
    index: ImageIndex,
    queries: Sequence[ComposedEvalQuery],
    vectors: Sequence[np.ndarray],
    labels: Sequence[tuple[list[str], list[str]]],
    depth: int,
    gamma: float,
    beta: float = 0.0,
    exclude_disliked: bool = False,
) -> list[list[str]]:
    """Round two. With nothing to subtract, this is round one unchanged."""
    ranked = []
    for query, vector, (disliked, liked) in zip(queries, vectors, labels, strict=True):
        moved = np.asarray(vector, dtype=np.float32)
        if disliked and gamma:
            moved = moved - gamma * np.mean(
                [index.vector_for(i) for i in disliked], axis=0, dtype=np.float32
            )
        if liked and beta:
            moved = moved + beta * np.mean(
                [index.vector_for(i) for i in liked], axis=0, dtype=np.float32
            )
        exclude = [query.base_item_id]
        if exclude_disliked:
            exclude.extend(disliked)
        ranked.append(
            index.search_vector(
                unit(moved), top_k=depth, exclude=exclude, strategy="s3_rocchio"
            ).item_ids
        )
    return ranked


def backfill(
    ranked: Sequence[list[str]], labels: Sequence[tuple[list[str], list[str]]], depth: int
) -> list[list[str]]:
    """Drop the rejected shoes and slide the rest of the same ranking up.

    No model call, no arithmetic, and it uses exactly the signal Rocchio uses.
    This is the baseline S3 has to beat to be worth building.
    """
    out = []
    for items, (disliked, _) in zip(ranked, labels, strict=True):
        rejected = set(disliked)
        out.append([i for i in items if i not in rejected][:depth])
    return out


def summarise(
    name: str,
    queries: Sequence[ComposedEvalQuery],
    ranked: Sequence[list[str]],
    attributes: dict[str, ItemAttributes],
    ks: Sequence[int],
) -> tuple[dict[str, list[float]], dict[str, float]]:
    scores = score_queries(queries, list(ranked), attributes, ks)
    means = {k: statistics.mean(v) if v else 0.0 for k, v in scores.items()}
    return scores, means


def sweep_dev(
    index: ImageIndex,
    queries: Sequence[ComposedEvalQuery],
    vectors: Sequence[np.ndarray],
    labels: Sequence[tuple[list[str], list[str]]],
    attributes: dict[str, ItemAttributes],
    ks: Sequence[int],
    gammas: Sequence[float],
    betas: Sequence[float],
) -> tuple[float, float, list[dict]]:
    """Pick gamma and beta on dev, so held-out stays an honest report."""
    depth = max(ks)
    rows = []
    print(f"\n  --- tuning on dev ({len(queries)} pairs) ---")
    print(f"    {'gamma':>6} {'beta':>6} {'cons@10':>8} {'new@10':>7} {'old@10':>7} {'r@10':>6}")
    for gamma in gammas:
        for beta in betas:
            ranked = rocchio(index, queries, vectors, labels, depth, gamma, beta)
            _, means = summarise("s3", queries, ranked, attributes, ks)
            rows.append({"gamma": gamma, "beta": beta, **means})
            print(
                f"    {gamma:>6.2f} {beta:>6.2f} {means[HEADLINE]:>8.3f}"
                f" {means['new_at_10']:>7.3f} {means['old_at_10']:>7.3f}"
                f" {means['recall_at_10']:>6.3f}"
            )
    best = max(rows, key=lambda r: r[HEADLINE])
    # The negative-only arm gets its own gamma. Handing it a gamma tuned
    # alongside a positive term it does not have would test the pair and
    # report it as the subtraction.
    best_neg = max((r for r in rows if r["beta"] == 0.0), key=lambda r: r[HEADLINE])
    # And the mirror of it. If the positive-only arm is as good as the pair,
    # then Rocchio's win is not the subtraction, which is the only thing S3
    # was being tried for.
    best_pos = max((r for r in rows if r["gamma"] == 0.0), key=lambda r: r[HEADLINE])
    print(f"    best on dev: gamma={best['gamma']}, beta={best['beta']}")
    print(f"    best with no positive term: gamma={best_neg['gamma']}")
    print(f"    best with no negative term: beta={best_pos['beta']}")
    return best["gamma"], best["beta"], best_neg["gamma"], best_pos["beta"], rows


def run_split(
    label_name: str,
    queries: Sequence[ComposedEvalQuery],
    index: ImageIndex,
    composed: ComposedSearcher,
    attributes: dict[str, ItemAttributes],
    ks: Sequence[int],
    alpha: float,
    gamma: float,
    beta: float,
    gamma_neg: float,
    beta_pos: float,
    vocabulary: Vocabulary,
    config: Config,
) -> dict:
    depth = max(ks)
    print(f"\n  --- {label_name} ({len(queries)} pairs) ---", flush=True)

    started = time.perf_counter()
    vectors, s1_ranked = round_one(index, composed, queries, alpha, depth)
    s1_seconds = (time.perf_counter() - started) / max(1, len(queries))

    labels = [label(q, r[:SHOWN], attributes) for q, r in zip(queries, s1_ranked, strict=True)]
    rejected = [len(d) for d, _ in labels]
    kept = [len(k) for _, k in labels]
    nothing = sum(1 for n in rejected if n == 0)
    print(
        f"    of the {SHOWN} shown: median {statistics.median(rejected):.0f} rejected, "
        f"median {statistics.median(kept):.0f} kept; "
        f"{nothing}/{len(queries)} queries had nothing to subtract"
    )

    arms: dict[str, list[list[str]]] = {"s1": s1_ranked}
    timings = {"s1": s1_seconds}
    for name, kwargs in (
        ("s3_neg", {"gamma": gamma_neg, "beta": 0.0}),
        ("s3_neg_excl", {"gamma": gamma_neg, "beta": 0.0, "exclude_disliked": True}),
        ("s3_pos", {"gamma": 0.0, "beta": beta_pos}),
        ("s3_rocchio", {"gamma": gamma, "beta": beta}),
    ):
        started = time.perf_counter()
        arms[name] = rocchio(index, queries, vectors, labels, depth, **kwargs)
        timings[name] = s1_seconds + (time.perf_counter() - started) / max(1, len(queries))
    # The arm that decides whether S3 ships: labels derived at serve time
    # from the parse and the catalogue, with nobody asked anything.
    parsed = [
        label_from_parse(q, r[:SHOWN], attributes, vocabulary)
        for q, r in zip(queries, s1_ranked, strict=True)
    ]
    found = sum(1 for _, _, ok in parsed)
    silent = sum(1 for liked, disliked, _ in parsed if not liked and not disliked)
    print(
        f"    V0's parser found the changed slot in {found}/{len(queries)} "
        f"({found / len(queries) * 100:.0f}%); {silent} turns parsed to nothing at all"
    )
    parsed_labels = [(d, lk) for lk, d, _ in parsed]
    sharp = [
        label_from_parse(q, r[:SHOWN], attributes, vocabulary, sharp=True)
        for q, r in zip(queries, s1_ranked, strict=True)
    ]
    sharp_labels = [(d, lk) for lk, d, _ in sharp]
    print(
        f"    disliked per turn: {statistics.mean(len(d) for d, _ in parsed_labels):.1f} "
        f"under the blunt rule, {statistics.mean(len(d) for d, _ in sharp_labels):.1f} "
        f"under the sharp one"
    )
    for name, lab in (("s3_parsed", parsed_labels), ("s3_parsed_sharp", sharp_labels)):
        started = time.perf_counter()
        arms[name] = rocchio(index, queries, vectors, lab, depth, gamma, beta)
        timings[name] = s1_seconds + (time.perf_counter() - started) / max(1, len(queries))

    started = time.perf_counter()
    arms["s1_backfill"] = backfill(s1_ranked, labels, depth)
    timings["s1_backfill"] = s1_seconds + (time.perf_counter() - started) / max(1, len(queries))

    scores, means = {}, {}
    for name, ranked in arms.items():
        scores[name], means[name] = summarise(name, queries, ranked, attributes, ks)

    order = (
        "s1", "s1_backfill", "s3_neg", "s3_neg_excl", "s3_pos", "s3_rocchio",
        "s3_parsed", "s3_parsed_sharp",
    )
    print(
        f"\n    {'strategy':<13} {'r@10':>6} {'new@10':>7}"
        f" {'old@10':>7} {'cons@10':>8} {'clean@10':>9} {'s/query':>8}"
    )
    for name in order:
        m = means[name]
        print(
            f"    {name:<13} {m['recall_at_10']:>6.3f}"
            f" {m['new_at_10']:>7.3f} {m['old_at_10']:>7.3f}"
            f" {m[HEADLINE]:>8.3f} {m['clean_at_10']:>9.3f} {timings[name]:>8.4f}"
        )

    def interval(values: list[float]) -> dict:
        c = bootstrap_ci(values, seed=config.seed)
        return {"mean": c.mean, "low": c.low, "high": c.high}

    print(f"\n    paired on {HEADLINE}, per query:")
    comparisons = {}
    for left, right in (
        ("s3_neg", "s1"),
        ("s3_neg_excl", "s1"),
        ("s3_pos", "s1"),
        ("s3_rocchio", "s1"),
        ("s1_backfill", "s1"),
        ("s3_neg_excl", "s1_backfill"),
        # The two that decide it: does the arithmetic beat drop-and-slide,
        # and does the subtraction add anything once you have positives?
        ("s3_rocchio", "s1_backfill"),
        ("s3_rocchio", "s3_pos"),
        # Serve-time labels against S1, against drop-and-slide given *perfect*
        # labels, and against the oracle arm -- the last being what imperfect
        # parsing costs.
        ("s3_parsed", "s1"),
        ("s3_parsed", "s1_backfill"),
        ("s3_parsed", "s3_rocchio"),
        ("s3_parsed_sharp", "s1"),
        ("s3_parsed_sharp", "s3_parsed"),
    ):
        d = paired_difference(scores[left][HEADLINE], scores[right][HEADLINE], seed=config.seed)
        comparisons[f"{left}_minus_{right}"] = d
        verdict = "no difference" if d["low"] <= 0 <= d["high"] else "separated"
        print(
            f"      {left:>12} - {right:<12} {d['mean']:+.3f}"
            f"  [{d['low']:+.3f}, {d['high']:+.3f}]  "
            f"{d['wins']}W/{d['losses']}L/{d['ties']}T  <- {verdict}"
        )

    print("\n    paired on clean_at_10 -- the same question with absence required:")
    for left, right in (
        ("s3_rocchio", "s3_pos"),
        ("s3_rocchio", "s1_backfill"),
        ("s3_neg", "s1"),
        ("s3_parsed", "s1_backfill"),
        ("s3_parsed_sharp", "s1_backfill"),
        ("s3_parsed_sharp", "s3_parsed"),
    ):
        d = paired_difference(scores[left]["clean_at_10"], scores[right]["clean_at_10"],
                              seed=config.seed)
        comparisons[f"clean:{left}_minus_{right}"] = d
        verdict = "no difference" if d["low"] <= 0 <= d["high"] else "separated"
        print(
            f"      {left:>12} - {right:<12} {d['mean']:+.3f}"
            f"  [{d['low']:+.3f}, {d['high']:+.3f}]  "
            f"{d['wins']}W/{d['losses']}L/{d['ties']}T  <- {verdict}"
        )

    return {
        "split": label_name,
        "pairs": len(queries),
        "alpha": alpha,
        "gamma": gamma,
        "beta": beta,
        "gamma_neg": gamma_neg,
        "beta_pos": beta_pos,
        "parse": {
            "found_changed_slot": found,
            "parsed_to_nothing": silent,
        },
        "labels": {
            "median_rejected": statistics.median(rejected),
            "median_kept": statistics.median(kept),
            "queries_with_nothing_to_subtract": nothing,
        },
        "means": means,
        "ci": {name: {m: interval(v) for m, v in s.items()} for name, s in scores.items()},
        "seconds_per_query": timings,
        "paired": comparisons,
    }


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    parser = argparse.ArgumentParser(description="Rocchio relevance feedback (S3), offline")
    parser.add_argument("--pairs", type=int, default=400)
    parser.add_argument("--model", default="fashion")
    parser.add_argument("--alpha", type=float, default=None, help="override S1's tuned alpha")
    parser.add_argument("--gammas", default="0,0.1,0.25,0.5,0.75,1.0")
    parser.add_argument("--betas", default="0,0.25,0.5,0.75,1.0")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    attributes = load_attributes(config)
    vocabulary = Vocabulary.from_catalogue(config)
    queries = build_composed(attributes, count=args.pairs, seed=config.seed)
    dev, held_out = split_dev_held_out(queries, seed=config.seed)
    print(f"composed pairs: {len(queries)}  ({len(dev)} dev, {len(held_out)} held out)")
    print("the same pairs S1 and S2 were measured on, scored the same way")

    spec = config.embedding.models[args.model]
    index = ImageIndex.for_model(config, spec)
    composed = ComposedSearcher(index, spec, config)
    alpha = composed.alpha if args.alpha is None else args.alpha
    print(f"  warming the encoder: {composed.warm():.1f} s")

    ks = sorted(config.retrieval.recall_ks)
    depth = max(ks)
    vectors, ranked = round_one(index, composed, dev, alpha, depth)
    labels = [label(q, r[:SHOWN], attributes) for q, r in zip(dev, ranked, strict=True)]
    gammas = [float(g) for g in args.gammas.split(",")]
    betas = [float(b) for b in args.betas.split(",")]
    gamma, beta, gamma_neg, beta_pos, sweep = sweep_dev(
        index, dev, vectors, labels, attributes, ks, gammas, betas
    )

    reports = [
        run_split(
            name, split, index, composed, attributes, ks, alpha,
            gamma, beta, gamma_neg, beta_pos, vocabulary, config,
        )
        for name, split in (("dev", dev), ("held_out", held_out))
    ]

    report = {
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "embedding_model": spec.label,
        "alpha": alpha,
        "gamma": gamma,
        "beta": beta,
        "gamma_neg": gamma_neg,
        "beta_pos": beta_pos,
        "pairs": len(queries),
        "seed": config.seed,
        "headline": HEADLINE,
        "shown": SHOWN,
        "labels_are_an_oracle": True,
        "dev_sweep": sweep,
        "splits": reports,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"\n  written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
