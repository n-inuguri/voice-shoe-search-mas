"""Query sets for the M1 go/no-go (D15).

UT Zappos50K ships attribute labels, not shopper sentences, so text queries
have to be built. Two sets, because a templated set alone would partly measure
the templates:

* **templated** - sampled target items rendered into a phrase from their own
  attributes. Has a known correct item, so exact-item recall is defined.
  Stratified by category and seeded.
* **handwritten** - natural shopper phrasings with stated attribute
  constraints and no single right answer. Only attribute-match precision is
  defined for these, and they are the check that the templated numbers are not
  an artefact of template wording.

Slots are drawn only from fields that are well populated. HeelHeight is
excluded: it is missing for 40% of the catalogue (see the notebook entry for
2026-11-17).
"""

from __future__ import annotations

import json
import random
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from shoesearch.catalogue.db import open_catalogue, split_values
from shoesearch.config import Config

#: Attribute slots a query may constrain, and how a retrieved item is checked.
#: "any" means the retrieved item needs at least one overlapping facet value.
SLOT_KINDS = {
    "sub_category": "equal",
    "category": "equal",
    "gender": "equal",
    "material": "any",
    "closure": "any",
    "toe_style": "any",
}


@dataclass(frozen=True)
class Query:
    """One text query, with what it asked for."""

    text: str
    constraints: dict[str, list[str]]
    target_id: str | None = None
    query_id: str = ""

    def slots(self) -> list[str]:
        return sorted(self.constraints)


@dataclass
class ItemAttributes:
    """The ground truth a retrieved item is judged against."""

    item_id: str
    category: str
    sub_category: str
    #: Multi-valued like the rest: "Men;Women" is two audiences, not one.
    gender: list[str] = field(default_factory=list)
    material: list[str] = field(default_factory=list)
    closure: list[str] = field(default_factory=list)
    toe_style: list[str] = field(default_factory=list)

    def values_for(self, slot: str) -> list[str]:
        value = getattr(self, slot)
        if value is None:
            return []
        return [value] if isinstance(value, str) else list(value)

    def satisfies(self, slot: str, wanted: Sequence[str]) -> bool:
        have = {v.lower() for v in self.values_for(slot)}
        want = {v.lower() for v in wanted}
        if not want:
            return True
        if SLOT_KINDS.get(slot) == "equal":
            return bool(have & want)
        return bool(have & want)

    def satisfies_all(self, constraints: dict[str, list[str]]) -> bool:
        return all(self.satisfies(slot, wanted) for slot, wanted in constraints.items())


def load_attributes(config: Config) -> dict[str, ItemAttributes]:
    """Every item's judgeable attributes, keyed by item id."""
    with open_catalogue(config.paths.db_path, read_only=True) as connection:
        rows = connection.execute(
            "SELECT item_id, category, sub_category, gender, material, closure, toe_style "
            "FROM items"
        ).fetchall()
    return {
        row["item_id"]: ItemAttributes(
            item_id=row["item_id"],
            category=row["category"],
            sub_category=row["sub_category"],
            gender=split_values(row["gender"]),
            material=split_values(row["material"]),
            closure=split_values(row["closure"]),
            toe_style=split_values(row["toe_style"]),
        )
        for row in rows
    }


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def render(attributes: ItemAttributes) -> tuple[str, dict[str, list[str]]]:
    """Turn one item's attributes into a shopper-ish phrase plus constraints.

    Kept deliberately plain. The phrasing is not meant to be realistic: that
    is what the hand-written set is for.
    """
    constraints: dict[str, list[str]] = {}
    pieces: list[str] = []

    material = attributes.material[0] if attributes.material else None
    if material:
        pieces.append(material.lower())
        constraints["material"] = [material]

    noun = attributes.sub_category
    if noun.lower() in {"boot", "boots"} or attributes.category == "Boots":
        noun = f"{attributes.sub_category} boots"
    pieces.append(noun.lower())
    constraints["sub_category"] = [attributes.sub_category]

    text = " ".join(pieces)

    if attributes.closure:
        closure = attributes.closure[0]
        text = f"{text} with {_article(closure)} {closure.lower()}"
        constraints["closure"] = [closure]

    if attributes.gender:
        gender = attributes.gender[0]
        text = f"{text} for {gender.lower()}"
        constraints["gender"] = [gender]

    return text, constraints


def build_templated(
    config: Config,
    attributes: dict[str, ItemAttributes],
    count: int = 500,
    min_slots: int = 3,
) -> list[Query]:
    """Sample targets stratified by category and render each as a query."""
    with open_catalogue(config.paths.db_path, read_only=True) as connection:
        rows = connection.execute(
            "SELECT item_id, category FROM items WHERE has_metadata = 1 ORDER BY item_id"
        ).fetchall()

    by_category: dict[str, list[str]] = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row["item_id"])

    rng = random.Random(config.seed)
    per_category = max(1, count // max(1, len(by_category)))
    queries: list[Query] = []

    for category in sorted(by_category):
        candidates = by_category[category]
        rng.shuffle(candidates)
        taken = 0
        for item_id in candidates:
            if taken >= per_category:
                break
            item = attributes.get(item_id)
            if item is None:
                continue
            text, constraints = render(item)
            if len(constraints) < min_slots:
                continue
            queries.append(
                Query(
                    text=text,
                    constraints=constraints,
                    target_id=item_id,
                    query_id=f"t-{len(queries):04d}",
                )
            )
            taken += 1

    return queries


def load_handwritten(path: Path) -> list[Query]:
    """Natural phrasings with stated constraints and no single right answer."""
    payload = json.loads(path.read_text())
    return [
        Query(
            text=entry["text"],
            constraints={k: list(v) for k, v in entry.get("constraints", {}).items()},
            target_id=None,
            query_id=entry.get("id", f"h-{i:03d}"),
        )
        for i, entry in enumerate(payload)
    ]


class ConstraintIndex:
    """How many catalogue items satisfy a query's constraints.

    Needed to read any precision or recall number honestly. A query that
    ~104 shoes satisfy equally well cannot have its one "correct" item
    reliably ranked first, and a metric that ignores that is measuring the
    catalogue's redundancy rather than the retrieval.

    An inverted index, because the naive scan is O(queries x catalogue).
    """

    def __init__(self, attributes: dict[str, ItemAttributes]) -> None:
        self.size = len(attributes)
        self._postings: dict[tuple[str, str], set[str]] = {}
        for item in attributes.values():
            for slot in SLOT_KINDS:
                for value in item.values_for(slot):
                    self._postings.setdefault((slot, value.lower()), set()).add(item.item_id)

    def matching(self, constraints: dict[str, list[str]]) -> set[str]:
        """Items satisfying every stated slot (overlap within a slot)."""
        result: set[str] | None = None
        for slot, wanted in constraints.items():
            union: set[str] = set()
            for value in wanted:
                union |= self._postings.get((slot, value.lower()), set())
            result = union if result is None else (result & union)
            if not result:
                return set()
        return result if result is not None else set()

    def matching_size(self, constraints: dict[str, list[str]]) -> int:
        return len(self.matching(constraints))

    def chance_precision(self, constraints: dict[str, list[str]]) -> float:
        """Attribute precision a random ranking would score."""
        return self.matching_size(constraints) / self.size if self.size else 0.0

    def oracle_recall_at(self, constraints: dict[str, list[str]], k: int) -> float:
        """Exact-item recall a *perfect* attribute matcher would score.

        It ranks every satisfying item above everything else, but has no way
        to order within that set, so the target lands uniformly at random
        among them. This is the ceiling the measured recall must be read
        against: where the ceiling is below the pass bar, the bar is wrong.
        """
        matches = self.matching_size(constraints)
        if matches == 0:
            return 0.0
        return min(1.0, k / matches)


def catalogue_size(config: Config) -> int:
    with open_catalogue(config.paths.db_path, read_only=True) as connection:
        row: sqlite3.Row = connection.execute("SELECT COUNT(*) AS n FROM items").fetchone()
    return int(row["n"])
