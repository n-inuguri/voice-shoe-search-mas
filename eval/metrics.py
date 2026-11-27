"""Retrieval metrics for the M1 go/no-go (D15).

Two metrics, because neither alone is honest on this catalogue:

* **Exact-item recall@k** asks whether the one shoe the query was built from
  came back. It is unambiguous, but UT Zappos50K is full of near-duplicates,
  so a correct-looking answer is routinely "wrong" at k=1. Reported across
  several k so the shape is visible, not just one number.
* **Attribute-match precision@k** asks what fraction of the top k satisfy the
  attributes the query actually stated. This is what a shopper would call a
  good result, and it is the only metric available for hand-written queries,
  which have no single right answer.

Means come with bootstrap confidence intervals, as the evaluation design
requires. A difference between two models that sits inside overlapping
intervals is not a finding.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from eval.query_sets import ItemAttributes


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.mean:.3f} [{self.low:.3f}, {self.high:.3f}]"


def bootstrap_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 17,
) -> Interval:
    """Percentile bootstrap over the mean."""
    if not values:
        return Interval(float("nan"), float("nan"), float("nan"))
    if len(values) == 1:
        only = float(values[0])
        return Interval(only, only, only)

    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(data, size=(resamples, len(data)), replace=True).mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return Interval(
        mean=float(data.mean()),
        low=float(np.quantile(draws, tail)),
        high=float(np.quantile(draws, 1.0 - tail)),
    )


def hit_at_k(ranked_ids: Sequence[str], target_id: str, k: int) -> bool:
    """Is the target among the first k results?"""
    return target_id in ranked_ids[:k]


def rank_of(ranked_ids: Sequence[str], target_id: str) -> int | None:
    """1-based rank of the target, or None if absent."""
    for position, item_id in enumerate(ranked_ids, start=1):
        if item_id == target_id:
            return position
    return None


def reciprocal_rank(ranked_ids: Sequence[str], target_id: str) -> float:
    rank = rank_of(ranked_ids, target_id)
    return 0.0 if rank is None else 1.0 / rank


def precision_at_k(
    ranked_ids: Sequence[str],
    k: int,
    is_relevant: Callable[[str], bool],
) -> float:
    """Fraction of the top k that satisfy ``is_relevant``."""
    top = ranked_ids[:k]
    if not top:
        return 0.0
    return sum(1 for item_id in top if is_relevant(item_id)) / len(top)


@dataclass
class RecallReport:
    """Aggregated results for one model over one query set."""

    model: str
    query_set: str
    queries: int
    recall: dict[int, Interval] = field(default_factory=dict)
    precision: dict[int, Interval] = field(default_factory=dict)
    mrr: Interval | None = None
    median_rank: float | None = None
    per_slot_precision: dict[str, float] = field(default_factory=dict)

    #: How deep the ranking was searched. ``median_rank`` is conditional on
    #: the target appearing within it, so the depth has to be reported with it.
    rank_depth: int = 0
    targets_found: int = 0
    #: Baselines. Without these the headline numbers cannot be read.
    median_matching_items: float | None = None
    chance_precision_at_10: float | None = None
    oracle_recall: dict[int, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "model": self.model,
            "query_set": self.query_set,
            "queries": self.queries,
            "recall_at": {
                str(k): {"mean": v.mean, "low": v.low, "high": v.high}
                for k, v in sorted(self.recall.items())
            },
            "attribute_precision_at": {
                str(k): {"mean": v.mean, "low": v.low, "high": v.high}
                for k, v in sorted(self.precision.items())
            },
            "mrr": None if self.mrr is None else self.mrr.mean,
            "median_rank_of_target_when_found": self.median_rank,
            "rank_search_depth": self.rank_depth,
            "targets_found_within_depth": self.targets_found,
            "per_slot_precision_at_10": self.per_slot_precision,
            "median_items_satisfying_the_query": self.median_matching_items,
            "chance_precision_at_10": self.chance_precision_at_10,
            "oracle_recall_at": {str(k): v for k, v in sorted(self.oracle_recall.items())},
        }


def summarise(
    model: str,
    query_set: str,
    hits: Mapping[int, Sequence[float]],
    precisions: Mapping[int, Sequence[float]],
    reciprocal_ranks: Sequence[float] = (),
    ranks: Sequence[int | None] = (),
    per_slot: Mapping[str, Sequence[float]] | None = None,
    seed: int = 17,
) -> RecallReport:
    found = [float(r) for r in ranks if r is not None]
    return RecallReport(
        model=model,
        query_set=query_set,
        queries=len(next(iter(hits.values()), [])),
        recall={k: bootstrap_ci(v, seed=seed) for k, v in hits.items()},
        precision={k: bootstrap_ci(v, seed=seed) for k, v in precisions.items()},
        mrr=bootstrap_ci(reciprocal_ranks, seed=seed) if reciprocal_ranks else None,
        median_rank=statistics.median(found) if found else None,
        per_slot_precision={
            slot: float(np.mean(values)) for slot, values in (per_slot or {}).items() if values
        },
    )


def constraint_precision_at_k(
    shown: Sequence[str],
    constraints: dict[str, list[str]],
    attributes: Mapping[str, ItemAttributes],
    k: int = 5,
) -> float | None:
    """Fraction of the top k that satisfy **every** target constraint.

    ``None`` when the page is empty or there is nothing to satisfy;
    ``satisfies_all({})`` is vacuously true and would hand every page a 1.0.
    """
    if not constraints:
        return None
    top = [attributes[item] for item in shown[:k] if item in attributes]
    if not top:
        return None
    return sum(1 for item in top if item.satisfies_all(constraints)) / len(top)


def best_turn_precision(
    turns: Iterable[Sequence[str]],
    constraints: dict[str, list[str]],
    attributes: Mapping[str, ItemAttributes],
    k: int = 5,
) -> float | None:
    """The best page the session ever put in front of the shopper.

    **Why this metric exists.** ``satisfied@k`` asks whether *any* shown shoe
    matches, and saturates: the easy and medium bands sit at 1.000, so a
    comparison cannot show a win there even if one exists. ``success@k`` asks
    for the exact target and floors instead, at 0.000 to 0.050 for every
    architecture, because ~125 shoes satisfy any four-attribute description
    (M1). The two bracket the useful range without covering it.

    Counting *how much* of the page matches lands between them, is continuous,
    and is computable from runs already recorded -- no re-run, and every
    comparison on the record gains resolution. Best turn rather than mean,
    because a session is a search and the shopper keeps the best page they
    were shown, not the average of them.
    """
    scores = [
        score
        for shown in turns
        if (score := constraint_precision_at_k(shown, constraints, attributes, k)) is not None
    ]
    return max(scores) if scores else None
