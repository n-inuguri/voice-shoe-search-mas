"""Query set for composed retrieval (S1, and later S2 and S3).

A composed query is "that one, but in suede". To score it automatically we
need pairs where the right answer is known, so pairs are mined from the
catalogue itself: two items that agree on **every** judgeable attribute except
one, which differs. The base item is the first, the target is the second, and
the feedback is a spoken phrasing of the one attribute that changed.

This makes the hard case explicit rather than hiding it. The base item's own
nearest neighbours are, by construction, shoes that agree with it on the
attribute the shopper just asked to change. A strategy that quietly ignores
the feedback lands in exactly that neighbourhood and scores zero here, which
is the point: ``eval/alpha_sweep.py`` reads S1 against that degenerate case.

The pairs are not natural speech -- real feedback is vaguer ("less chunky",
"something smarter"). They are the measurable floor. Vaguer feedback needs the
simulated shopper, which arrives with the eval harness.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from eval.query_sets import SLOT_KINDS, ItemAttributes

#: Slots a shopper could plausibly ask to change mid-conversation, and how the
#: request is phrased. Category is excluded: "but make it a sandal instead of a
#: boot" is a new search, not a refinement of this one.
CHANGEABLE_SLOTS = ("material", "closure", "toe_style", "sub_category")


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def phrase_change(slot: str, value: str) -> str:
    """How a shopper would ask for this one attribute to change."""
    lowered = value.lower()
    if slot == "material":
        return f"but in {lowered}"
    if slot in {"closure", "toe_style"}:
        return f"but with {_article(lowered)} {lowered}"
    if slot == "sub_category":
        return f"but {lowered} instead"
    if slot == "gender":
        return f"but for {lowered}"
    return f"but {lowered}"


@dataclass(frozen=True)
class ComposedEvalQuery:
    """A base item, a spoken change, and the item that change points to."""

    base_item_id: str
    feedback: str
    target_id: str
    #: The slot the feedback asks to change, and the value it asks for.
    changed_slot: str
    changed_to: list[str]
    #: What the base item has in that slot, i.e. what the shopper is moving
    #: away from. Reported, because "did it leave the old value behind" is a
    #: different question from "did it reach the new one".
    changed_from: list[str] = field(default_factory=list)
    #: Everything the result should satisfy: the base item's unchanged
    #: attributes plus the requested new value.
    constraints: dict[str, list[str]] = field(default_factory=dict)
    query_id: str = ""


def is_real_change(before: str, after: str) -> bool:
    """Is moving from ``before`` to ``after`` a change a shopper would notice?

    Zappos' vocabulary contains refinements of itself: Leather, Patent
    Leather, Full-grain leather, Nappa Leather. "Leather, but in full-grain
    leather" is not a request anyone makes, and scoring it would flatter any
    strategy twice over -- the base item already half-satisfies the target, and
    the nearest neighbours of a leather shoe are leather shoes.

    The mechanical rule, which needs no hand-maintained synonym table: reject
    the pair when one value's words are a subset of the other's.
    """
    before_words = set(before.lower().replace("-", " ").split())
    after_words = set(after.lower().replace("-", " ").split())
    if not before_words or not after_words:
        return False
    return not (before_words <= after_words or after_words <= before_words)


def _signature(item: ItemAttributes, skip: str) -> tuple:
    """An item's attributes with one slot removed, as a hashable key."""
    return tuple(
        (slot, tuple(sorted(v.lower() for v in item.values_for(slot))))
        for slot in sorted(SLOT_KINDS)
        if slot != skip
    )


def build_composed(
    attributes: dict[str, ItemAttributes],
    count: int = 400,
    seed: int = 17,
    slots: Sequence[str] = CHANGEABLE_SLOTS,
    eligible_ids: set[str] | None = None,
) -> list[ComposedEvalQuery]:
    """Mine base/target pairs differing in exactly one attribute.

    Stratified across ``slots`` so one easy slot cannot carry the result, and
    seeded so the set is the same on every run.
    """
    rng = random.Random(seed)
    per_slot = max(1, count // max(1, len(slots)))
    queries: list[ComposedEvalQuery] = []

    for changed_slot in slots:
        # Group items that agree on everything except this slot.
        groups: dict[tuple, list[ItemAttributes]] = {}
        for item in attributes.values():
            if eligible_ids is not None and item.item_id not in eligible_ids:
                continue
            values = item.values_for(changed_slot)
            # One value only: "leather and suede" -> "but in suede" is already
            # half true, and a half-true request is not a measurable change.
            if len(values) != 1:
                continue
            groups.setdefault(_signature(item, changed_slot), []).append(item)

        candidates = [g for g in groups.values() if len(g) > 1]
        rng.shuffle(candidates)

        taken = 0
        for group in candidates:
            if taken >= per_slot:
                break
            members = sorted(group, key=lambda i: i.item_id)
            rng.shuffle(members)
            base = members[0]
            base_value = base.values_for(changed_slot)[0]
            target = next(
                (
                    m
                    for m in members[1:]
                    if is_real_change(base_value, m.values_for(changed_slot)[0])
                ),
                None,
            )
            if target is None:
                continue

            new_value = target.values_for(changed_slot)[0]
            constraints = {
                slot: list(base.values_for(slot))
                for slot in SLOT_KINDS
                if slot != changed_slot and base.values_for(slot)
            }
            constraints[changed_slot] = [new_value]

            query = ComposedEvalQuery(
                base_item_id=base.item_id,
                feedback=phrase_change(changed_slot, new_value),
                target_id=target.item_id,
                changed_slot=changed_slot,
                changed_to=[new_value],
                changed_from=list(base.values_for(changed_slot)),
                constraints=constraints,
                query_id=f"c-{len(queries):04d}",
            )
            queries.append(query)
            taken += 1

    return queries


def split_dev_held_out(
    queries: Sequence[ComposedEvalQuery],
    dev_fraction: float = 0.4,
    seed: int = 17,
) -> tuple[list[ComposedEvalQuery], list[ComposedEvalQuery]]:
    """Split for tuning, so alpha is not chosen on the numbers it is reported on.

    Stratified by changed slot, because the slots are not equally easy and an
    unstratified split would make dev and held-out different problems.
    """
    rng = random.Random(seed)
    by_slot: dict[str, list[ComposedEvalQuery]] = {}
    for query in queries:
        by_slot.setdefault(query.changed_slot, []).append(query)

    dev: list[ComposedEvalQuery] = []
    held_out: list[ComposedEvalQuery] = []
    for slot in sorted(by_slot):
        members = sorted(by_slot[slot], key=lambda q: q.query_id)
        rng.shuffle(members)
        cut = int(round(len(members) * dev_fraction))
        dev.extend(members[:cut])
        held_out.extend(members[cut:])
    return dev, held_out
