"""V0: the conventional NLU pipeline.

Intent classification by rules, slot filling from a catalogue vocabulary, a
fixed dialogue policy, retrieval, and templated replies. No LLM anywhere.

This is the baseline the agent variants must beat. It is deliberately a
faithful conventional pipeline rather than a straw man: brittleness on
free-form relative feedback ("same but less chunky") should come from the
approach, not from an implementation built to lose.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from shoesearch.agents.interface import (
    Done,
    DoneReason,
    Event,
    SessionState,
    ShowResults,
    Speak,
    Utterance,
)
from shoesearch.agents.tools import SearchTools
from shoesearch.config import Config


class Intent(StrEnum):
    SEARCH = "search"
    REFINE = "refine"
    ACCEPT = "accept"
    REJECT = "reject"
    GREET = "greet"
    UNKNOWN = "unknown"


ACCEPT_PATTERNS = (
    r"\b(that'?s (the one|it)|perfect|exactly|love it|i'?ll take|yes[, ]*that)\b",
    r"\b(great|lovely),? thanks\b",
)
REJECT_PATTERNS = (r"\b(no|nope|not (that|those|these)|none of (them|these)|wrong)\b",)
GREET_PATTERNS = (r"^\s*(hi|hello|hey|good (morning|afternoon|evening))\b",)
REFINE_PATTERNS = (
    r"\b(same but|more|less|darker|lighter|cheaper|bigger|smaller|instead|rather|like (that|the) )",
)
#: An explicit request to abandon the current search and start a new one.
#: Slots persist across every other turn (D18): a conventional slot-filling
#: system keeps what it has been told until it is overwritten or reset, and a
#: baseline that forgot everything whenever the shopper said "something with a
#: zipper" would be a straw man, not a conventional pipeline. V0's real
#: weakness is relative feedback that names no slot at all ("less chunky"),
#: which no amount of slot bookkeeping fixes.
RESET_PATTERNS = (
    r"\b(start (over|again)|start from scratch|forget (that|it|those|everything)|never mind)\b",
    r"\b(new search|different search|something (completely |entirely )?different)\b",
    r"\b(actually,? (i|let'?s|show|can|could))\b",
    r"^\s*(show me |i want |looking for )?something else\b",
)

#: Colour words are not a Zappos metadata field, but shoppers always use them,
#: so the pipeline passes them through to the text query.
COLOURS = (
    "black",
    "white",
    "brown",
    "tan",
    "beige",
    "grey",
    "gray",
    "silver",
    "gold",
    "red",
    "burgundy",
    "pink",
    "orange",
    "yellow",
    "green",
    "olive",
    "blue",
    "navy",
    "purple",
    "cream",
    "ivory",
    "nude",
)


def slot_key(text: str) -> str:
    """Fold text to the form slot matching compares in.

    **Used for both sides, which is the entire point.** This used to be done
    in two places: the shopper's words had punctuation stripped, while the
    vocabulary was only lower-cased. Nine catalogue values contain a hyphen or
    a semicolon, so they could never match anything -- "Mid-Calf", "Pull-on",
    "Slip-On", "T-Strap", "Full-grain leather". The shopper said "with a
    slip-on", V0 extracted no closure at all, and nothing anywhere said so.

    That cost 31 of the scripted shopper's 179 turns (17.3%) **with a perfect
    transcript**, "with a slip-on" alone being 17 of them. It stayed invisible
    because every measurement compared V0 against V0: the spike scored slots
    from the transcript against slots from the true text, and both sides
    dropped the same values.
    """
    return " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())


@dataclass(frozen=True)
class Vocabulary:
    """Slot values, folded by :func:`slot_key`, mapped back to their spelling."""

    categories: Mapping[str, str] = field(default_factory=dict)
    sub_categories: Mapping[str, str] = field(default_factory=dict)
    genders: Mapping[str, str] = field(default_factory=dict)
    materials: Mapping[str, str] = field(default_factory=dict)
    closures: Mapping[str, str] = field(default_factory=dict)
    brands: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_values(
        cls,
        categories: Iterable[str] = (),
        sub_categories: Iterable[str] = (),
        genders: Iterable[str] = (),
        materials: Iterable[str] = (),
        closures: Iterable[str] = (),
        brands: Iterable[str] = (),
    ) -> Vocabulary:
        index = lambda values: {slot_key(v): v for v in values if v and slot_key(v)}  # noqa: E731
        return cls(
            categories=index(categories),
            sub_categories=index(sub_categories),
            genders=index(genders),
            materials=index(materials),
            closures=index(closures),
            brands=index(brands),
        )

    @classmethod
    def from_catalogue(cls, config: Config) -> Vocabulary:
        """Read the slot vocabulary out of the ingested catalogue.

        Multi-valued slots come from ``item_facets``, not from the raw column:
        the raw ``Material`` has 941 distinct strings because it stores
        semicolon-separated lists, while the exploded facet has 63 real values
        (see the notebook entry for 2026-11-17). Matching against the raw
        strings would miss most of the catalogue.
        """
        from shoesearch.catalogue.db import open_catalogue, split_values

        with open_catalogue(config.paths.db_path, read_only=True) as connection:

            def column(name: str) -> list[str]:
                return [
                    row[0]
                    for row in connection.execute(
                        f"SELECT DISTINCT {name} FROM items WHERE {name} IS NOT NULL AND {name} != ''"  # noqa: E501, S608
                    )
                ]

            def facet(name: str) -> list[str]:
                return [
                    row[0]
                    for row in connection.execute(
                        "SELECT DISTINCT value FROM item_facets WHERE facet = ?", (name,)
                    )
                ]

            return cls.from_values(
                categories=column("category"),
                sub_categories=column("sub_category"),
                # Exploded, for the same reason materials are: ``gender`` is a
                # raw column holding "Men;Women" and "Boys;Girls", which match
                # nothing a shopper says and would be nonsense as a slot value.
                genders=[g for raw in column("gender") for g in split_values(raw)],
                materials=facet("material"),
                closures=facet("closure"),
                brands=column("brand"),
            )


@dataclass
class Slots:
    category: str | None = None
    sub_category: str | None = None
    gender: str | None = None
    material: str | None = None
    closure: str | None = None
    colour: str | None = None

    def filled(self) -> dict[str, str]:
        return {k: v for k, v in vars(self).items() if v}

    def is_empty(self) -> bool:
        return not self.filled()

    def merge(self, other: Slots) -> Slots:
        """Later turns override earlier ones, but never erase them."""
        merged = Slots(**vars(self))
        for key, value in other.filled().items():
            setattr(merged, key, value)
        return merged

    def as_query(self) -> str:
        """Render slots as the text query the retrieval tools expect."""
        parts = [
            self.colour,
            self.material,
            self.closure,
            self.sub_category or self.category,
        ]
        text = " ".join(p for p in parts if p)
        if self.gender:
            text = f"{text} for {self.gender.lower()}"
        return text.strip()


def classify(text: str) -> Intent:
    """Rule-based intent classification, in priority order."""
    lowered = text.lower().strip()
    if not lowered:
        return Intent.UNKNOWN
    if _any_match(lowered, ACCEPT_PATTERNS):
        return Intent.ACCEPT
    if _any_match(lowered, GREET_PATTERNS) and len(lowered.split()) <= 4:
        return Intent.GREET
    if _any_match(lowered, REFINE_PATTERNS):
        return Intent.REFINE
    if _any_match(lowered, REJECT_PATTERNS):
        return Intent.REJECT
    return Intent.SEARCH


def wants_reset(text: str) -> bool:
    """Did the shopper ask to abandon the current search? (D18)

    Separate from intent: "start over, I need men's sandals" is both a reset
    and a search, and conflating them is what made the old rule drop slots on
    an ordinary refinement.
    """
    return _any_match(text.lower().strip(), RESET_PATTERNS)


def _any_match(text: str, patterns: Sequence[str]) -> bool:
    return any(re.search(p, text) for p in patterns)


def extract_slots(text: str, vocabulary: Vocabulary) -> Slots:
    """Longest-match slot filling against the catalogue vocabulary."""
    lowered = f" {slot_key(text)} "
    slots = Slots()
    for field_name, table in (
        ("sub_category", vocabulary.sub_categories),
        ("category", vocabulary.categories),
        ("gender", vocabulary.genders),
        ("material", vocabulary.materials),
        ("closure", vocabulary.closures),
    ):
        match = _longest_match(lowered, table)
        if match:
            setattr(slots, field_name, match)
    for colour in COLOURS:
        if f" {colour} " in lowered:
            slots.colour = colour
            break
    return slots


def _longest_match(padded_text: str, table: Mapping[str, str]) -> str | None:
    """Prefer 'Sneakers and Athletic Shoes' over 'Shoes'."""
    best: str | None = None
    for lowered in table:
        if f" {lowered} " in padded_text and (best is None or len(lowered) > len(best)):
            best = lowered
    return None if best is None else table[best]


class V0Pipeline:
    """Intent -> slots -> policy -> retrieval -> template."""

    name = "V0"

    def __init__(
        self,
        tools: SearchTools,
        vocabulary: Vocabulary,
        top_k: int = 10,
        max_turns: int = 8,
    ) -> None:
        self.tools = tools
        self.vocabulary = vocabulary
        self.top_k = top_k
        self.max_turns = max_turns
        self._slots: dict[str, Slots] = {}

    async def respond(self, session: SessionState, utterance: Utterance) -> AsyncIterator[Event]:
        session.record_turn(utterance)
        intent = classify(utterance.text)

        if intent is Intent.ACCEPT:
            yield Speak("Glad that worked. Happy shopping.")
            yield Done(DoneReason.SATISFIED)
            return

        if intent is Intent.GREET:
            yield Speak("Hello. What kind of shoe are you looking for?")
            return

        previous = self._slots.get(session.session_id, Slots())
        turn_slots = extract_slots(utterance.text, self.vocabulary)
        # Slots persist by default and are dropped only when the shopper says
        # so (D18). The earlier rule -- replace unless the utterance matched a
        # refinement keyword -- threw away "ankle boots, leather, women" on
        # "something with a zipper" and returned sneakers.
        slots = turn_slots if wants_reset(utterance.text) else previous.merge(turn_slots)
        self._slots[session.session_id] = slots

        if slots.is_empty():
            yield Speak(self._clarify(intent))
            if session.turn_number >= self.max_turns:
                yield Done(DoneReason.TURN_LIMIT)
            return

        result = self.tools.search_text(slots.as_query(), top_k=self.top_k)
        session.record_results(result.hits)

        yield Speak(self._describe(slots, len(result)))
        yield ShowResults(hits=result.hits, strategy="v0_slots")

        if session.turn_number >= self.max_turns:
            yield Done(DoneReason.TURN_LIMIT)

    def _clarify(self, intent: Intent) -> str:
        if intent is Intent.REFINE:
            return "Could you tell me which of those to start from, and what to change?"
        if intent is Intent.REJECT:
            return "Understood. What should I look for instead?"
        return "What kind of shoe are you after? A style, a colour or a material all help."

    def _describe(self, slots: Slots, count: int) -> str:
        described = slots.as_query() or "shoes"
        if count == 0:
            return f"I could not find anything matching {described}. Shall we try something else?"
        return f"Here are {count} options for {described}."
