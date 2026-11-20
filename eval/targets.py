"""Target sampling for the evaluation harness.

The protocol asks for about 60 hidden targets stratified by difficulty, split
20 dev / 40 held out (architecture.md section 6). Difficulty is **near-duplicate
density**: how crowded the target's own neighbourhood is in embedding space.

That choice is not cosmetic. The M1 go/no-go established that a median of 125
shoes satisfy a four-attribute description equally, so "find this exact shoe"
is easy or impossible depending almost entirely on how many look-alikes the
target has. Sampling without stratifying would let a run's score drift with
whichever shoes happened to be drawn, and H4 ("V3 helps on hard targets but
not easy ones") cannot be tested at all unless hard and easy are measured
rather than assumed.

Difficulty here is a property of the catalogue and the encoder, not of any
architecture, so it is computed once and cached.
"""

from __future__ import annotations

import json
import random
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from eval.query_sets import ItemAttributes
from shoesearch.retrieval.search import ImageIndex

#: Neighbours inspected when scoring how crowded a target's neighbourhood is.
NEIGHBOURHOOD = 20

#: Difficulty bands, by quantile of the neighbourhood score.
BANDS = ("easy", "medium", "hard")

#: Attributes a shopper can actually say out loud. HeelHeight is excluded
#: throughout: it is missing for 40% of the catalogue.
DESCRIBABLE = ("category", "sub_category", "gender", "material", "closure")


@dataclass(frozen=True)
class Target:
    """One hidden shoe the simulated shopper is trying to reach."""

    item_id: str
    #: Mean cosine similarity to its NEIGHBOURHOOD nearest neighbours. Higher
    #: means more look-alikes, which means harder to **single out**.
    neighbour_density: float
    band: str
    #: Carried so the shopper can describe the shoe without another DB read.
    attributes: dict[str, list[str]]
    #: How many catalogue items satisfy this target's full description.
    #: Fewer means harder to **be satisfied by**, which is the opposite
    #: direction from ``neighbour_density``; see ``band_of``. Defaults to 0
    #: so a targets.json written before this existed still loads.
    constraint_matches: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def neighbour_density(index: ImageIndex, item_ids: list[str], k: int = NEIGHBOURHOOD) -> np.ndarray:
    """Mean similarity to the k nearest neighbours, excluding the item itself.

    One batched matmul rather than a search per item: at 50k x 512 the full
    similarity matrix for a few thousand candidates is a few hundred MB, so it
    is chunked.
    """
    positions = [index.position_of(i) for i in item_ids]
    queries = index.vectors[positions]

    densities = np.empty(len(item_ids), dtype=np.float32)
    chunk = 512
    for start in range(0, len(item_ids), chunk):
        block = queries[start : start + chunk]
        similarities = block @ index.vectors.T
        # Drop each row's own perfect match before taking the top k.
        for row, position in enumerate(positions[start : start + chunk]):
            similarities[row, position] = -np.inf
        top = np.partition(similarities, -k, axis=1)[:, -k:]
        densities[start : start + chunk] = top.mean(axis=1)
    return densities


def constraint_matches(
    attributes: dict[str, ItemAttributes], item_ids: Sequence[str]
) -> np.ndarray:
    """How many catalogue items satisfy each item's **own full description**.

    This is the quantity ``satisfied@k`` is scored against, so it is the one
    difficulty has to be measured in. M1 found a median of 125 shoes satisfy a
    four-attribute description, and that spread is the difficulty: a target
    described by something 400 shoes share is easy to satisfy and a target
    only three shoes share is hard.

    Computed by intersecting posting lists rather than by calling
    ``satisfies_all`` 150 million times. Multi-valued slots union before they
    intersect, matching ``ItemAttributes.satisfies``, which is an overlap test
    rather than an equality one.
    """
    postings: dict[str, dict[str, set[str]]] = {slot: {} for slot in DESCRIBABLE}
    for item_id, item in attributes.items():
        for slot in DESCRIBABLE:
            for value in item.values_for(slot):
                postings[slot].setdefault(value.lower(), set()).add(item_id)

    counts = []
    for item_id in item_ids:
        item = attributes[item_id]
        matching: set[str] | None = None
        for slot in DESCRIBABLE:
            values = item.values_for(slot)
            if not values:
                continue
            wanted: set[str] = set()
            for value in values:
                wanted |= postings[slot].get(value.lower(), set())
            matching = wanted if matching is None else matching & wanted
        counts.append(len(attributes) if matching is None else len(matching))
    return np.asarray(counts, dtype=np.int64)


def band_of(counts: np.ndarray) -> tuple[list[str], float, float]:
    """Label each count, and return the two cut points used.

    **The direction is the whole point of this function.** Difficulty here is
    scarcity of satisfying items, so *fewer* matches is *harder* -- the
    reverse of ``neighbour_density``, where more look-alikes is harder. The
    first banding used density for both, which inverted the labels against the
    metric actually reported: V0 scored satisfied@10 of 1.000 on "hard"
    targets and 0.611 on "easy" ones in the 2026-11-20 pilot, because a
    crowded neighbourhood is hard to single one shoe out of but easy to
    satisfy a description from.
    """
    lower, upper = (float(q) for q in np.quantile(counts, [1 / 3, 2 / 3]))
    labels = [
        "hard" if count < lower else ("medium" if count < upper else "easy") for count in counts
    ]
    return labels, lower, upper


def _per_band(total: int, bands: int) -> list[int]:
    """Split ``total`` across ``bands``, giving the remainder away.

    ``total // bands`` silently dropped it: the dev split asked for 20 across
    three bands, got 6 each, and ran 18 targets while every document said 20.
    """
    base, extra = divmod(total, bands)
    return [base + (1 if position < extra else 0) for position in range(bands)]


def reband(targets: list[Target], attributes: dict[str, ItemAttributes]) -> list[Target]:
    """Relabel existing targets without redrawing them.

    Re-sampling would discard the sessions already run against these item ids.
    The bands come out uneven, because the original draw was stratified on a
    different quantity, but uneven bands on real sessions beat even bands that
    cost a re-run.
    """
    item_ids = [t.item_id for t in targets]
    counts = constraint_matches(attributes, item_ids)
    labels, _, _ = band_of(counts)
    return [
        replace(target, band=label, constraint_matches=int(count))
        for target, label, count in zip(targets, labels, counts, strict=True)
    ]


def sample_targets(
    index: ImageIndex,
    attributes: dict[str, ItemAttributes],
    count: int = 60,
    seed: int = 17,
    candidate_pool: int = 3000,
    required_slots: int = 3,
) -> list[Target]:
    """Draw ``count`` targets, evenly across difficulty bands.

    Only items with at least ``required_slots`` populated attributes are
    eligible: a shopper cannot describe a shoe the catalogue says nothing
    about, and a target nobody can describe measures the metadata, not the
    system.
    """
    rng = random.Random(seed)

    eligible = sorted(
        item_id
        for item_id, item in attributes.items()
        if item_id in index
        and sum(1 for slot in DESCRIBABLE if item.values_for(slot)) >= required_slots
    )
    if not eligible:
        return []

    # Scoring every item is wasteful; a seeded pool is enough to band from.
    pool = eligible if len(eligible) <= candidate_pool else rng.sample(eligible, candidate_pool)
    pool.sort()
    densities = neighbour_density(index, pool)
    # Banded on how scarce a satisfying item is, not on how crowded the
    # neighbourhood is. Density is still carried on every target, because it
    # is the right difficulty for exact-item success and the architecture
    # specifies it; it is no longer what decides the label.
    counts = constraint_matches(attributes, pool)
    labels, _, _ = band_of(counts)

    banded: dict[str, list[tuple[str, float, int]]] = {band: [] for band in BANDS}
    for item_id, density, label, matches in zip(pool, densities, labels, counts, strict=True):
        banded[label].append((item_id, float(density), int(matches)))

    wanted = dict(zip(BANDS, _per_band(count, len(BANDS)), strict=True))
    targets: list[Target] = []
    for band in BANDS:
        members = sorted(banded[band])
        rng.shuffle(members)
        for item_id, density, matches in members[: wanted[band]]:
            item = attributes[item_id]
            targets.append(
                Target(
                    item_id=item_id,
                    neighbour_density=density,
                    band=band,
                    attributes={
                        slot: item.values_for(slot) for slot in DESCRIBABLE if item.values_for(slot)
                    },
                    constraint_matches=matches,
                )
            )
    targets.sort(key=lambda t: t.item_id)
    return targets


def split_dev_held_out(
    targets: list[Target], dev_count: int = 20, seed: int = 17
) -> tuple[list[Target], list[Target]]:
    """Split by difficulty band, so dev and held-out are the same problem."""
    rng = random.Random(seed)
    by_band: dict[str, list[Target]] = {}
    for target in targets:
        by_band.setdefault(target.band, []).append(target)

    bands = sorted(by_band)
    # The remainder is distributed, not dropped: 20 across three bands is
    # 7/7/6, not 6/6/6. Integer division ran an 18-target dev split while
    # every document, this signature included, said 20.
    share = dict(zip(bands, _per_band(dev_count, max(1, len(bands))), strict=True))
    dev: list[Target] = []
    held_out: list[Target] = []
    for band in bands:
        members = sorted(by_band[band], key=lambda t: t.item_id)
        rng.shuffle(members)
        take = share[band]
        dev.extend(members[:take])
        held_out.extend(members[take:])
    return dev, held_out


def save_targets(targets: list[Target], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([t.as_dict() for t in targets], indent=2))


def load_targets(path: Path) -> list[Target]:
    return [Target(**entry) for entry in json.loads(path.read_text())]


def describe_bands(targets: list[Target]) -> str:
    """One line per band, for the run log."""
    lines = []
    for band in BANDS:
        members = [t for t in targets if t.band == band]
        if not members:
            continue
        densities = [t.neighbour_density for t in members]
        matches = [t.constraint_matches for t in members]
        lines.append(
            f"    {band:<7} {len(members):>3} targets, "
            f"satisfying items {statistics.median(matches):>6.0f} "
            f"[{min(matches)}, {max(matches)}]"
            f"   neighbour similarity {statistics.mean(densities):.3f}"
        )
    return "\n".join(lines)
