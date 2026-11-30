"""The simulated shopper.

Two implementations behind one ``Shopper`` protocol, so the harness never
learns which it is driving.

:class:`ScriptedShopper` is deterministic, costs nothing, and runs without
Ollama, which is what makes it usable as a regression check on every commit.
It is **not** a stand-in for a person: it names catalogue attributes plainly,
because those are the only things it knows. A real shopper says "a bit less
chunky", which names no catalogue field at all, and that gap is precisely what
the agent variants are supposed to close. Scripted numbers are therefore a
floor and a regression guard, never evidence about V0 versus V4 on natural
speech. That caveat belongs beside any number it produces.

:class:`LLMShopper` (D8) is a model from a **different family** than the one
the system thinks with, so the system cannot score well merely by sharing its
evaluator's habits. It still knows the target's attributes -- it has to, or
there is no ground truth to measure against -- but it is told to say them in
its own words and to decide for itself when it has been shown the shoe. That
buys two things the scripted shopper cannot give: phrasing a slot table does
not contain, and a wrong acceptance when the grid merely looks right, which is
recorded as a false accept rather than hidden as a win.

Neither is a human. The LLM shopper is more natural than the scripted one, not
natural; what it says is still conditioned on a list of attributes it was
handed. Recorded voice, not this, is what settles a question about real speech.

Both reveal the hidden target gradually and react to what was actually shown,
rather than replaying a fixed script.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from eval.query_sets import ItemAttributes
from eval.targets import DESCRIBABLE, Target
from shoesearch.llm.router import ModelRouter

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


OPENING_PROMPT = """You are shopping for shoes, talking to a shop assistant.
You have one specific pair in mind:

{wanted}

Say the first thing you would say out loud. Name the kind of shoe and one
other detail, and hold the rest back -- nobody lists every requirement at once.

Rules:
- one short spoken sentence
- say it in your own words, not as a list of features
- no brands, prices or sizes
- reply with the sentence only, nothing else
"""

REACT_PROMPT = """You are shopping for shoes, talking to a shop assistant.
You want:

{wanted}

You have already said:
{said}

The assistant is showing you these:
{shown}

If one of them is the pair you want, you are done. Otherwise say one short
thing to steer them closer, raising something you have not raised yet. Say it
in your own words -- you are speaking, not filling in a form.

Reply with only JSON, one of:
{{"done": "no", "say": "something I can zip up"}}
{{"done": "found", "say": "that's the one, thanks"}}
{{"done": "give_up", "say": "never mind, thanks anyway"}}
"""


def describe_target(attributes: dict[str, list[str]]) -> str:
    """The hidden shoe as a shopper would hold it in mind."""
    lines = []
    for slot in DESCRIBABLE:
        values = attributes.get(slot) or []
        if values:
            lines.append(f"- {slot.replace('_', ' ')}: {values[0].lower()}")
    return "\n".join(lines) if lines else "- any shoes"


def describe_shown(
    shown: Sequence[str], attributes: dict[str, ItemAttributes], limit: int = 5
) -> str:
    """What is on the grid, in the words a person would read off it.

    Capped at ``limit`` because a shopper glances at the top of a page rather
    than auditing all ten. The cap is also what keeps the prompt short enough
    that the shopper is not the slowest thing in the turn.
    """
    lines = []
    for item_id in list(shown)[:limit]:
        item = attributes.get(item_id)
        if item is None:
            continue
        parts = [v[0].lower() for slot in DESCRIBABLE if (v := item.values_for(slot))]
        lines.append(f"- {', '.join(parts)}")
    return "\n".join(lines) if lines else "- nothing yet"


def parse_reaction(text: str) -> tuple[str, str] | None:
    """Pull ``(done, say)`` out of whatever the model produced.

    Forgiving for the same reason V1's tool-call parser is: a strict parser
    measures the parser. Returns None when nothing usable is there, and the
    caller then falls back and counts it.
    """
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text

    spans: list[str] = []
    starts: list[int] = []
    for position, char in enumerate(candidate):
        if char == "{":
            starts.append(position)
        elif char == "}" and starts:
            spans.append(candidate[starts.pop() : position + 1])

    for blob in sorted(spans, key=len, reverse=True):
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        done = str(parsed.get("done", "no")).strip().lower()
        say = str(parsed.get("say") or "").strip()
        if done not in {"no", "found", "give_up"}:
            done = "found" if "found" in done else "no"
        if done == "no" and not say:
            continue
        return done, say
    return None


@dataclass
class LLMShopper:
    """A model shopping for a hidden target, one utterance at a time.

    It decides for itself when it has been shown the shoe. That is deliberate
    and it is the point: a shopper who accepts the wrong pair is a real
    outcome, and the harness scores success from the catalogue independently,
    so a premature "that's the one" shows up as a false accept instead of as a
    win. :attr:`false_accepts` counts them.

    Every reply the model cannot be parsed from falls back to the scripted
    shopper's next move, so one bad generation costs a turn's naturalness
    rather than the session. :attr:`fallbacks` counts those, and a run with
    many of them is reporting on the parser, not on the architecture.
    """

    target: Target
    router: ModelRouter
    seed: int = 17
    #: The reaction prompt, injectable so an experiment can vary it without
    #: forking the shopper. Defaults to the shipped one, so every run already
    #: on disk and every future run that does not ask for a variant is
    #: unaffected.
    react_prompt: str = REACT_PROMPT
    #: What has been said out loud, for the prompt and for the record.
    said: list[str] = field(default_factory=list)
    fallbacks: int = 0
    false_accepts: int = 0
    #: Turns where the model said something it had already said.
    repeats: int = 0
    _satisfied: bool = False
    _gave_up: bool = False

    def __post_init__(self) -> None:
        # The scripted shopper is the understudy, not a second implementation:
        # it holds the reveal order used whenever a generation is unusable.
        self._scripted = ScriptedShopper(target=self.target, seed=self.seed)

    @property
    def target_id(self) -> str:
        return self.target.item_id

    @property
    def satisfied(self) -> bool:
        return self._satisfied

    @property
    def gave_up(self) -> bool:
        return self._gave_up

    def _wanted(self) -> str:
        return describe_target(self.target.attributes)

    def opening(self) -> str:
        response = self.router.complete(
            OPENING_PROMPT.format(wanted=self._wanted()),
            purpose="shopper_opening",
        )
        spoken = _first_sentence(response.text)
        if not spoken:
            self.fallbacks += 1
            spoken = self._scripted.opening()
        else:
            # Keep the understudy's bookkeeping in step, so a later fallback
            # does not repeat something the model has already said.
            self._scripted.opening()
        self.said.append(spoken)
        return spoken

    def react(self, shown: Sequence[str], attributes: dict[str, ItemAttributes]) -> str | None:
        response = self.router.complete(
            self.react_prompt.format(
                wanted=self._wanted(),
                said="\n".join(f"- {s}" for s in self.said) or "- nothing yet",
                shown=describe_shown(shown, attributes),
            ),
            purpose="shopper_react",
        )
        parsed = parse_reaction(response.text)
        if parsed is None:
            self.fallbacks += 1
            reply = self._scripted.react(shown, attributes)
            if reply is None:
                self._satisfied = self._scripted.satisfied
                self._gave_up = self._scripted.gave_up
                return None
            self.said.append(reply)
            return reply

        done, say = parsed
        if done == "found":
            self._satisfied = True
            if self.target_id not in shown:
                self.false_accepts += 1
            return None
        if done == "give_up":
            self._gave_up = True
            return None

        # Saying the same thing twice leaves the query unchanged, so the turn
        # buys nothing and the session runs to the limit looking busy. The
        # scripted shopper gives up rather than repeat itself for exactly this
        # reason; an LLM that loops gets the same treatment, and the count is
        # kept so a run reporting many of them can be read as the shopper
        # failing rather than the architecture.
        if _said_before(say, self.said):
            self.repeats += 1
            self._gave_up = True
            return None

        self._scripted.react(shown, attributes)
        self.said.append(say)
        return say


def _said_before(say: str, already: Sequence[str]) -> bool:
    """Has this been said already, allowing for punctuation and filler?

    Compared on content words, not on the raw string: "show me something with
    a buckle" and "something with a buckle, please" are the same turn as far
    as retrieval is concerned, and retrieval is what a turn is for.
    """

    def key(text: str) -> frozenset[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        return frozenset(w for w in words if w not in _FILLER)

    wanted = key(say)
    if not wanted:
        return True
    return any(key(earlier) == wanted for earlier in already)


#: Words that carry no constraint, so two utterances differing only in these
#: are the same request. Written against the tokeniser above, which splits on
#: non-alphanumerics: "I'm" arrives as "i" and "m", so the fragments are
#: listed rather than the contraction.
_FILLER = frozenset(
    """
    i m s t a an the some please can could you me my we show looking look for
    of with that this it is are was be like want would need something anything
    options option see have has got and or but to do any
    """.split()  # noqa: SIM905 - one readable block beats a 45-element literal
)


def _first_sentence(text: str) -> str:
    """One spoken line out of a model that may have written a paragraph."""
    cleaned = " ".join(text.replace("\n", " ").split()).strip().strip('"')
    if not cleaned:
        return ""
    match = re.search(r"^(.+?[.?!])(\s|$)", cleaned)
    return (match.group(1) if match else cleaned).strip()
