"""The one interface every architecture implements.

V0 to V4 differ in how they decide what to say and show; they do not differ in
how they are driven. The eval harness and the web UI both consume this stream,
which is what keeps the comparison between architectures honest.

Events stream rather than returning once, so a talker-reasoner (V2) can speak
before its results are ready.

Three changes from the sketch in the architecture doc (I1):

* ``respond`` is an ``async def`` returning an ``AsyncIterator``. The sketch's
  signature was not valid as written.
* ``ShowResults`` carries ranked hits and the strategy that produced them, not
  bare ids. success@k needs ranks, and attributing a result to a strategy is
  the whole point of the S1/S2/S3 comparison.
* ``Done`` carries a reason. A session that ended because the shopper was
  happy and one that ran out of turns are different outcomes, and the metrics
  must not confuse them.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol, runtime_checkable

from shoesearch.retrieval.search import SearchHit


@dataclass(frozen=True)
class Utterance:
    """One shopper turn: a transcript, with audio only when the turn was spoken."""

    text: str
    audio_path: str | None = None


@dataclass(frozen=True)
class Speak:
    """Assistant speech, sent to TTS (or scored directly in evaluation)."""

    text: str


@dataclass(frozen=True)
class ShowResults:
    """A ranked page of items for the results grid."""

    hits: list[SearchHit]
    strategy: str = "unknown"

    @property
    def item_ids(self) -> list[str]:
        return [hit.item_id for hit in self.hits]

    def rank_of(self, item_id: str) -> int | None:
        for hit in self.hits:
            if hit.item_id == item_id:
                return hit.rank
        return None


class DoneReason(StrEnum):
    SATISFIED = "satisfied"
    """The shopper indicated they are happy."""

    TURN_LIMIT = "turn_limit"
    """The session hit its turn budget."""

    ABANDONED = "abandoned"
    """The shopper gave up."""

    ERROR = "error"
    """The architecture could not continue."""


@dataclass(frozen=True)
class Done:
    """The turn ended the session. The reason separates success from give-up."""

    reason: DoneReason = DoneReason.SATISFIED
    detail: str | None = None


Event = Speak | ShowResults | Done


@dataclass
class SessionState:
    """What the architecture may carry between turns.

    Deliberately plain: every variant reads and writes the same state, so a
    difference in results is a difference in reasoning, not in bookkeeping.
    """

    session_id: str
    turns: list[Utterance] = field(default_factory=list)
    shown: list[str] = field(default_factory=list)
    liked: list[str] = field(default_factory=list)
    disliked: list[str] = field(default_factory=list)
    preference_summary: str = ""
    last_results: list[SearchHit] = field(default_factory=list)

    @property
    def turn_number(self) -> int:
        return len(self.turns)

    def record_turn(self, utterance: Utterance) -> None:
        self.turns.append(utterance)

    def record_results(self, hits: list[SearchHit]) -> None:
        self.last_results = list(hits)
        seen = set(self.shown)
        self.shown.extend(hit.item_id for hit in hits if hit.item_id not in seen)

    def like(self, item_id: str) -> None:
        _move(item_id, into=self.liked, out_of=self.disliked)

    def dislike(self, item_id: str) -> None:
        _move(item_id, into=self.disliked, out_of=self.liked)


def _move(item_id: str, into: list[str], out_of: list[str]) -> None:
    """A shopper changing their mind replaces the old opinion, never both."""
    if item_id in out_of:
        out_of.remove(item_id)
    if item_id not in into:
        into.append(item_id)


@runtime_checkable
class Architecture(Protocol):
    """V0 to V4 implement exactly this."""

    name: str

    def respond(self, session: SessionState, utterance: Utterance) -> AsyncIterator[Event]:
        """Stream the events for one shopper turn."""
        ...


async def collect(stream: AsyncIterator[Event]) -> list[Event]:
    """Drain a response stream. Convenience for tests and the eval harness."""
    return [event async for event in stream]
