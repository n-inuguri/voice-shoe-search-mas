"""The simulated shopper.

M1 ships the scripted one. It is deterministic, costs nothing, and runs
without Ollama, which is what makes it usable as a regression check on every
commit. M2 replaces it with an LLM from a different model family (D8), behind
the same ``Shopper`` protocol, so the harness does not change.

The scripted shopper is **not** a stand-in for a person. It names attributes
plainly, because those are the only things it knows. A real shopper says "a
bit less chunky", which names no catalogue field at all, and that gap is
precisely what the agent variants are supposed to close. Scripted numbers are
therefore a floor and a regression guard, never evidence about V0 versus V4 on
natural speech. That caveat belongs beside any number this produces.

What it does do faithfully: it reveals its hidden target gradually and reacts
to what was actually shown, rather than replaying a fixed script. Each turn it
picks an attribute of the target that the current results mostly lack, so the
conversation applies pressure where retrieval is failing.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from eval.query_sets import ItemAttributes
from eval.targets import Target

#: The order attributes get revealed in. Shape first, then the details a
#: shopper would add when the first page is not right.
#:
#: ``category`` is the fallback for the shape slot, never an addition to it.
#: Said on its own it comes out as the bare word "shoes", which carries no
#: information and wasted a turn in the first harness run.
REVEAL_ORDER = ("sub_category", "gender", "material", "closure")
FALLBACK_SHAPE = "category"


@runtime_checkable
class Shopper(Protocol):
    """What the harness needs from any shopper, scripted or LLM."""

    target_id: str

    def opening(self) -> str:
        """The first utterance, before anything has been shown."""
        ...

    def react(self, shown: Sequence[str], attributes: dict[str, ItemAttributes]) -> str | None:
        """Respond to a page of results, or None when satisfied."""
        ...


def _phrase(slot: str, value: str) -> str:
    lowered = value.lower()
    if slot == "gender":
        return f"for {lowered}"
    if slot == "material":
        return f"in {lowered}"
    if slot == "closure":
        article = "an" if lowered[:1] in "aeiou" else "a"
        return f"with {article} {lowered}"
    return lowered


@dataclass
class ScriptedShopper:
    """Reveals a hidden target one attribute at a time, guided by the results."""

    target: Target
    seed: int = 17
    #: Attributes already said out loud, so it does not repeat itself.
    _said: list[str] = field(default_factory=list)
    _satisfied: bool = False
    _gave_up: bool = False

    def __post_init__(self) -> None:
        self._rng = random.Random(f"{self.seed}-{self.target.item_id}")

    @property
    def target_id(self) -> str:
        return self.target.item_id

    @property
    def satisfied(self) -> bool:
        return self._satisfied

    @property
    def gave_up(self) -> bool:
        """Ran out of things to say without finding the shoe."""
        return self._gave_up

    def _order(self) -> tuple[str, ...]:
        """Reveal order for this target, with the shape slot resolved."""
        if "sub_category" in self.target.attributes:
            return REVEAL_ORDER
        return (FALLBACK_SHAPE, *(s for s in REVEAL_ORDER if s != "sub_category"))

    def _available(self) -> list[str]:
        return [
            slot
            for slot in self._order()
            if slot in self.target.attributes and slot not in self._said
        ]

    def opening(self) -> str:
        """Open with the shape of the shoe, plus one more detail.

        Two slots, not five: a shopper who stated everything at once would be
        testing single-shot retrieval, which the go/no-go already measured.
        The point of the harness is what happens over several turns.
        """
        order = self._order()
        opening_slots = [s for s in order[:2] if s in self.target.attributes]
        if not opening_slots:
            opening_slots = self._available()[:1]
        self._said.extend(opening_slots)

        parts = [_phrase(slot, self.target.attributes[slot][0]) for slot in opening_slots]
        return "I'm looking for " + " ".join(parts) if parts else "I'm looking for shoes"

    def react(self, shown: Sequence[str], attributes: dict[str, ItemAttributes]) -> str | None:
        """Ask for whichever unsaid attribute the results are worst at."""
        if self.target_id in shown:
            self._satisfied = True
            return None

        available = self._available()
        if not available:
            # Everything this shopper knows has been said. Repeating it, as an
            # earlier version did, left the query unchanged and burned four of
            # the eight turns on identical utterances. Giving up is the honest
            # outcome and keeps `abandoned` distinct from `satisfied`.
            self._gave_up = True
            return None

        top = [attributes[i] for i in shown[:10] if i in attributes]
        order = self._order()

        def miss_rate(slot: str) -> float:
            if not top:
                return 1.0
            wanted = self.target.attributes[slot]
            return 1.0 - sum(1 for item in top if item.satisfies(slot, wanted)) / len(top)

        # Worst-served attribute first; ties broken by the reveal order.
        slot = max(available, key=lambda s: (miss_rate(s), -order.index(s)))
        self._said.append(slot)
        return _phrase(slot, self.target.attributes[slot][0])
