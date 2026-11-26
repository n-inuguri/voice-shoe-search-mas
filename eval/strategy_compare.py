"""S1 against S2 on one query set: does composing in embedding space beat rewriting? (H2)

``alpha_sweep`` brackets S1 with two degenerate cases -- ``alpha=0`` ignores
the feedback, text-only ignores the base item -- and both fail for opposite
reasons. Neither is a serious competitor. **S2 is**: the model sees the base
item's recorded attributes *and* the feedback, writes one description of the
shoe the shopper now wants, and that is searched text to image. It is the
strong text baseline the sweep deliberately left out of its own scope.

Four strategies over identical pairs, scored by ``alpha_sweep.score_queries``
so the numbers are commensurable with every S1 number already on the record:

* **image-only** (``alpha=0``) -- the feedback discarded.
* **text-only** -- the base item discarded.
* **S1** at the configured alpha.
* **S2** -- one model call per query, through the router.

The headline is **cons@10**: what fraction of the top 10 satisfy the *whole*
refined request, the base item's unchanged attributes and the requested new
one. It is the only metric of the four with an interior optimum, and the only
one both degenerate cases fail.

**Cost is part of the result, not a footnote.** S1 is one encode, about 7 ms.
S2 is a model call plus an encode, about 1.5 s locally -- roughly 200x. A tie
on cons@10 is therefore a loss for S2, and this script prints the cost beside
the accuracy so the two cannot be quoted apart.

Rewrites are cached under ``data/cache`` keyed by a content hash of the model
and the prompt, so re-running the comparison costs encoder time rather than
another ten minutes of model time.

Usage::

    uv run python eval/strategy_compare.py --pairs 60 --backend ollama
    uv run python eval/strategy_compare.py --pairs 400 --backend ollama --out eval/runs/s2.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.alpha_sweep import score_queries  # noqa: E402
from eval.composed_queries import (  # noqa: E402
    ComposedEvalQuery,
    build_composed,
    split_dev_held_out,
)
from eval.metrics import bootstrap_ci  # noqa: E402
from eval.query_sets import ItemAttributes, load_attributes  # noqa: E402
from shoesearch.config import Config, load_config  # noqa: E402
from shoesearch.llm.router import FakeLLM, ModelRouter  # noqa: E402
from shoesearch.retrieval.compose import ComposedQuery, ComposedSearcher, compose_s1  # noqa: E402
from shoesearch.retrieval.rewrite import RewriteSearcher  # noqa: E402
from shoesearch.retrieval.search import ImageIndex, TextToImageSearcher  # noqa: E402
from shoesearch.tracing import Tracer  # noqa: E402

HEADLINE = "constraints_at_10"


class RewriteCache:
    """Content-hashed rewrites on disk (a working rule: cache the expensive bits).

    Keyed on the model **and** the prompt, so changing either the checkpoint or
    the prompt invalidates the entry rather than silently serving a rewrite
    produced by something else. That is the failure mode a cache keyed on the
    feedback alone would have, and it would be invisible in the results.
    """

    def __init__(self, path: Path, model: str) -> None:
        self.path = path
        self.model = model
        self.entries: dict[str, str] = {}
        self.hits = 0
        self.misses = 0
        if path.exists():
            try:
                self.entries = json.loads(path.read_text())
            except ValueError:
                self.entries = {}

    def key(self, prompt: str) -> str:
        return hashlib.sha256(f"{self.model}\x00{prompt}".encode()).hexdigest()[:32]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, indent=0, sort_keys=True))


class CachingRewriter(RewriteSearcher):
    """``RewriteSearcher`` that consults the cache before the model.

    Subclassed rather than built into the searcher: the online path never sees
    the same feedback twice, so a cache there would be dead weight carrying a
    staleness risk for no benefit.
    """

    def __init__(self, *args, cache: RewriteCache, **kwargs) -> None:  # noqa: ANN002, ANN003
        super().__init__(*args, **kwargs)
        self.cache = cache

    def rewrite(self, base_item_id: str, feedback: str) -> str:
        from shoesearch.retrieval.rewrite import REWRITE_PROMPT, describe

        attributes = self.details([base_item_id]).get(base_item_id, {})
        prompt = REWRITE_PROMPT.format(attributes=describe(attributes), feedback=feedback)
        key = self.cache.key(prompt)
        if key in self.cache.entries:
            self.cache.hits += 1
            self.last_rewrite = self.cache.entries[key]
            return self.last_rewrite
        self.cache.misses += 1
        text = super().rewrite(base_item_id, feedback)
        self.cache.entries[key] = text
        self.last_rewrite = text
        return text


def ranked_image_only(
    index: ImageIndex, searcher: ComposedSearcher, queries: Sequence[ComposedEvalQuery], depth: int
) -> list[list[str]]:
    feedback = searcher.embed_feedback([q.feedback for q in queries])
    return [
        index.search_vector(
            compose_s1(index.vector_for(q.base_item_id), feedback[i], 0.0),
            top_k=depth,
            exclude=(q.base_item_id,),
            strategy="image_only",
        ).item_ids
        for i, q in enumerate(queries)
    ]


def ranked_text_only(
    index: ImageIndex, searcher: ComposedSearcher, queries: Sequence[ComposedEvalQuery], depth: int
) -> list[list[str]]:
    feedback = searcher.embed_feedback([q.feedback for q in queries])
    return [
        index.search_vector(
            feedback[i], top_k=depth, exclude=(q.base_item_id,), strategy="text_only"
        ).item_ids
        for i, q in enumerate(queries)
    ]


def ranked_s1(
    index: ImageIndex,
    searcher: ComposedSearcher,
    queries: Sequence[ComposedEvalQuery],
    depth: int,
    alpha: float,
) -> list[list[str]]:
    feedback = searcher.embed_feedback([q.feedback for q in queries])
    return [
        index.search_vector(
            compose_s1(index.vector_for(q.base_item_id), feedback[i], alpha),
            top_k=depth,
            exclude=(q.base_item_id,),
            strategy="s1_composition",
        ).item_ids
        for i, q in enumerate(queries)
    ]


def ranked_s2(
    rewriter: RewriteSearcher, queries: Sequence[ComposedEvalQuery], depth: int, label: str
) -> tuple[list[list[str]], list[str]]:
    """Run S2, keeping every rewrite so the raw output can be read.

    Three of this milestone's nine apparatus faults were visible only in raw
    output and not in any aggregate. S2's query is the model's own sentence, so
    it is exactly the kind of thing that can be wrong in a way the metrics
    report as "the strategy is bad".
    """
    print(f"    S2 on {len(queries)} {label} pairs (one model call each)", flush=True)
    ranked: list[list[str]] = []
    rewrites: list[str] = []
    for i, query in enumerate(queries, start=1):
        result = rewriter.search(ComposedQuery(query.base_item_id, query.feedback), top_k=depth)
        ranked.append(result.item_ids)
        rewrites.append(rewriter.last_rewrite)
        if i % 25 == 0 or i == len(queries):
            print(f"      {i}/{len(queries)} rewritten", flush=True)
    return ranked, rewrites


def paired_difference(a: list[float], b: list[float], seed: int = 17, n: int = 2000) -> dict:
    """Bootstrap the per-query difference, not the two means separately.

    cons@10 is a fraction of the top ten, not a win or a loss, so a sign test
    throws away most of the signal. Resampling the *paired* differences keeps
    the pairing that makes the comparison powerful at this sample size.
    """
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return {
        "mean": statistics.mean(diffs),
        "low": means[int(0.025 * n)],
        "high": means[int(0.975 * n)],
        "wins": sum(1 for d in diffs if d > 0),
        "losses": sum(1 for d in diffs if d < 0),
        "ties": sum(1 for d in diffs if d == 0),
    }


def run_split(
    label: str,
    queries: Sequence[ComposedEvalQuery],
    index: ImageIndex,
    composed: ComposedSearcher,
    rewriter: RewriteSearcher,
    attributes: dict[str, ItemAttributes],
    ks: Sequence[int],
    alpha: float,
    config: Config,
) -> dict:
    depth = max(ks)
    print(f"\n  --- {label} ({len(queries)} pairs) ---", flush=True)

    timings: dict[str, float] = {}
    ranked: dict[str, list[list[str]]] = {}
    for name, fn in (
        ("image_only", lambda: ranked_image_only(index, composed, queries, depth)),
        ("text_only", lambda: ranked_text_only(index, composed, queries, depth)),
        ("s1", lambda: ranked_s1(index, composed, queries, depth, alpha)),
        ("s2", lambda: ranked_s2(rewriter, queries, depth, label)),
    ):
        started = time.perf_counter()
        produced = fn()
        if name == "s2":
            ranked[name], rewrites = produced
        else:
            ranked[name] = produced
        timings[name] = (time.perf_counter() - started) / max(1, len(queries))

    # Read the model's own queries, not only the scores they produced.
    print("\n    what S2 actually searched for:")
    for query, rewrite in list(zip(queries, rewrites, strict=True))[:5]:
        print(f"      {query.feedback!r}  ->  {rewrite!r}")
    lengths = [len(r.split()) for r in rewrites]
    distinct = len(set(rewrites))
    print(
        f"      {distinct}/{len(rewrites)} distinct, "
        f"median {statistics.median(lengths):.0f} words, longest {max(lengths)}"
    )

    scores = {name: score_queries(queries, lists, attributes, ks) for name, lists in ranked.items()}
    means = {
        name: {k: statistics.mean(v) if v else 0.0 for k, v in s.items()}
        for name, s in scores.items()
    }

    print(
        f"    {'strategy':<12} {'r@10':>6} {'r@50':>6} {'new@10':>7}"
        f" {'old@10':>7} {'cons@10':>8} {'clean@10':>9} {'s/query':>8}"
    )
    for name in ("image_only", "text_only", "s1", "s2"):
        m = means[name]
        print(
            f"    {name:<12} {m['recall_at_10']:>6.3f} {m['recall_at_50']:>6.3f}"
            f" {m['new_at_10']:>7.3f} {m['old_at_10']:>7.3f}"
            f" {m[HEADLINE]:>8.3f} {m['clean_at_10']:>9.3f} {timings[name]:>8.3f}"
        )

    def interval(values: list[float]) -> dict:
        c = bootstrap_ci(values, seed=config.seed)
        return {"mean": c.mean, "low": c.low, "high": c.high}

    ci = {name: {m: interval(v) for m, v in s.items()} for name, s in scores.items()}

    print(f"\n    paired on {HEADLINE}, per query:")
    comparisons = {}
    for left, right in (("s2", "s1"), ("s2", "text_only"), ("s1", "image_only")):
        d = paired_difference(scores[left][HEADLINE], scores[right][HEADLINE], seed=config.seed)
        comparisons[f"{left}_minus_{right}"] = d
        verdict = "no difference" if d["low"] <= 0 <= d["high"] else "separated"
        print(
            f"      {left:>10} - {right:<11} {d['mean']:+.3f}"
            f"  [{d['low']:+.3f}, {d['high']:+.3f}]  "
            f"{d['wins']}W/{d['losses']}L/{d['ties']}T  <- {verdict}"
        )

    return {
        "split": label,
        "pairs": len(queries),
        "alpha": alpha,
        "means": means,
        "ci": ci,
        "seconds_per_query": timings,
        "paired": comparisons,
        "rewrites": {
            "distinct": distinct,
            "median_words": statistics.median(lengths),
            "max_words": max(lengths),
            "examples": [
                {"feedback": q.feedback, "rewrite": r}
                for q, r in list(zip(queries, rewrites, strict=True))[:20]
            ],
        },
    }


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    parser = argparse.ArgumentParser(description="S1 versus S2 on composed queries (H2)")
    parser.add_argument("--pairs", type=int, default=400, help="composed pairs to mine")
    parser.add_argument("--backend", default="ollama", choices=("ollama", "fake"))
    parser.add_argument("--model", default="fashion", help="embedding model label")
    parser.add_argument("--alpha", type=float, default=None, help="override S1's tuned alpha")
    parser.add_argument("--splits", default="dev,held_out")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    attributes = load_attributes(config)
    queries = build_composed(attributes, count=args.pairs, seed=config.seed)
    dev, held_out = split_dev_held_out(queries, seed=config.seed)
    print(f"composed pairs: {len(queries)}  ({len(dev)} dev, {len(held_out)} held out)")
    print(f"example: base {queries[0].base_item_id} + {queries[0].feedback!r}")

    spec = config.embedding.models[args.model]
    index = ImageIndex.for_model(config, spec)
    composed = ComposedSearcher(index, spec, config)
    searcher = TextToImageSearcher(index, spec, config)
    alpha = composed.alpha if args.alpha is None else args.alpha

    if args.backend == "ollama":
        from shoesearch.llm.ollama import OllamaBackend

        backend = OllamaBackend(config.llm.model, host=config.llm.host)
        model_name = config.llm.model
    else:
        backend = FakeLLM(handler=lambda prompt: "a suede ankle boot for women")
        model_name = "fake"
    router = ModelRouter({"retrieval": backend}, default="retrieval", tracer=Tracer())

    def details(ids):  # noqa: ANN001, ANN202
        out = {}
        for item_id in ids:
            item = attributes.get(item_id)
            if item is not None:
                out[item_id] = {
                    slot: item.values_for(slot)
                    for slot in ("gender", "sub_category", "category", "material", "closure",
                                 "toe_style")
                }
        return out

    cache = RewriteCache(Path(config.paths.cache_dir) / "s2_rewrites.json", model=model_name)
    rewriter = (
        RewriteSearcher(searcher, router, details)
        if args.no_cache
        else CachingRewriter(searcher, router, details, cache=cache)
    )

    print(f"  warming the encoder: {searcher.warm():.1f} s")
    composed.__dict__["encoder"] = searcher.encoder

    ks = sorted(config.retrieval.recall_ks)
    wanted = {s.strip() for s in args.splits.split(",")}
    reports = []
    for label, split in (("dev", dev), ("held_out", held_out)):
        if label in wanted:
            reports.append(
                run_split(label, split, index, composed, rewriter, attributes, ks, alpha, config)
            )

    if not args.no_cache:
        cache.save()
        print(f"\n  rewrite cache: {cache.hits} hits, {cache.misses} misses -> {cache.path}")
    if rewriter.fallbacks:
        print(f"  WARNING: {rewriter.fallbacks} empty rewrites fell back to the feedback alone")

    report = {
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "embedding_model": spec.label,
        "rewrite_model": model_name,
        "alpha": alpha,
        "pairs": len(queries),
        "seed": config.seed,
        "headline": HEADLINE,
        "splits": reports,
        "rewrite_fallbacks": rewriter.fallbacks,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"\n  written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
