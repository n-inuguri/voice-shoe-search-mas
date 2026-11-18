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
from dataclasses import asdict, dataclass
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
    #: means more look-alikes, which means harder to single out.
    neighbour_density: float
    band: str
    #: Carried so the shopper can describe the shoe without another DB read.
    attributes: dict[str, list[str]]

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

    lower, upper = np.quantile(densities, [1 / 3, 2 / 3])
    banded: dict[str, list[tuple[str, float]]] = {band: [] for band in BANDS}
    for item_id, density in zip(pool, densities, strict=True):
        band = "easy" if density < lower else ("medium" if density < upper else "hard")
        banded[band].append((item_id, float(density)))

    per_band = max(1, count // len(BANDS))
    targets: list[Target] = []
    for band in BANDS:
        members = sorted(banded[band])
        rng.shuffle(members)
        for item_id, density in members[:per_band]:
            item = attributes[item_id]
            targets.append(
                Target(
                    item_id=item_id,
                    neighbour_density=density,
                    band=band,
                    attributes={
                        slot: item.values_for(slot) for slot in DESCRIBABLE if item.values_for(slot)
                    },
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

    dev_per_band = max(1, dev_count // max(1, len(by_band)))
    dev: list[Target] = []
    held_out: list[Target] = []
    for band in sorted(by_band):
        members = sorted(by_band[band], key=lambda t: t.item_id)
        rng.shuffle(members)
        dev.extend(members[:dev_per_band])
        held_out.extend(members[dev_per_band:])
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
        lines.append(
            f"    {band:<7} {len(members):>3} targets, "
            f"neighbour similarity {statistics.mean(densities):.3f} "
            f"[{min(densities):.3f}, {max(densities):.3f}]"
        )
    return "\n".join(lines)
