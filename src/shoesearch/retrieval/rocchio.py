"""S3: Rocchio relevance feedback over the image index.

``normalize(query + beta * centroid(liked) - gamma * centroid(disliked))``

The one refinement strategy with a subtraction term. S1 adds a feedback
vector to an image vector and S2 writes a description and searches for it;
neither can express absence, because a CLIP text encoder has no syntax for
"without" (D41), which is the same wall V0 hit at the slot layer (D31).

What the offline probe found, on 240 held-out pairs with oracle labels
(``eval/rocchio_probe.py``, D45):

* **The positive term is what wins.** cons@10 0.150 for the full form against
  0.151 for positive-only -- the subtraction adds nothing to it -- and 0.115
  for S1. It beats S2's 0.141 at roughly 350x less cost.
* **The negative term is the only thing that removes the old value.** old@10
  0.408 -> 0.105, where S1, S2 and the positive term all leave it above 0.22.
  That improvement is invisible to cons@10, which never asks whether a shoe
  still carries what the shopper rejected, so ``clean_at_10`` was added to
  see it.

Both terms are kept and both are tunable, because they do different jobs and
only one of them is in the headline metric.

Costs one index search and no model call: about 0.7 ms more than S1.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from shoesearch.catalogue.db import split_values
from shoesearch.config import Config
from shoesearch.retrieval.search import ImageIndex, SearchResult

#: Tuned on the dev half of the 400 mined pairs, held out reported (D45).
#: Jointly rather than one at a time: the best gamma with no positive term is
#: 0.1, and with one it is 0.5, because the positive term is what holds the
#: neighbourhood together while the subtraction pushes away from it.
DEFAULT_BETA = 0.75
DEFAULT_GAMMA = 0.5


@dataclass(frozen=True)
class RelevanceQuery:
    """A query vector plus what the shopper has said about what they've seen.

    ``query`` is whatever produced the current results -- an S1 composition,
    a text embedding, an item vector. S3 moves it rather than replacing it,
    so it composes with the other strategies instead of competing with them.
    """

    query: np.ndarray
    liked: Sequence[str] = field(default_factory=tuple)
    disliked: Sequence[str] = field(default_factory=tuple)

    @property
    def has_feedback(self) -> bool:
        return bool(self.liked) or bool(self.disliked)


def slot_values(row: Mapping[str, object] | None, slot: str) -> list[str]:
    """One attribute of a catalogue row as a list, however it is stored.

    ``fetch_items`` hands back raw SQLite rows, where a multi-valued slot is
    a semicolon-joined string ("Men;Women"), while tests and the eval set
    hand back lists. Both arrive here.
    """
    if row is None:
        return []
    value = row.get(slot)
    if value is None:
        return []
    if isinstance(value, str):
        return split_values(value)
    if isinstance(value, Sequence):
        return [str(v) for v in value if str(v).strip()]
    return [str(value)]


def satisfies(row: Mapping[str, object] | None, slot: str, wanted: Sequence[str]) -> bool:
    """Case-folded overlap, matching how the eval set judges a result.

    An empty ``wanted`` is satisfied by anything, which keeps "the parse
    found nothing for this slot" from silently rejecting the catalogue.

    A bare ``str`` is refused rather than iterated. It is a ``Sequence[str]``
    to Python, so ``satisfies(row, "gender", "Women")`` would compare the
    *letters* of the word against the slot's values and quietly return False
    for everything -- a whole run of labels reading as total failure with no
    error anywhere. The MAST labeller was written against this signature and
    did exactly that; the shipped caller wraps correctly, so nothing in the
    product was affected, but a footgun that only the author's own care
    defuses is worth removing.
    """
    if isinstance(wanted, str):
        raise TypeError(f"wanted must be a sequence of values, not the string {wanted!r}")
    want = {str(v).casefold() for v in wanted if str(v).strip()}
    if not want:
        return True
    return bool({v.casefold() for v in slot_values(row, slot)} & want)


def label_shown(
    shown: Sequence[str],
    rows: Mapping[str, Mapping[str, object]],
    wanted: Mapping[str, str],
    base_row: Mapping[str, object] | None = None,
    sharp: bool = False,
) -> tuple[list[str], list[str]]:
    """Judge the shoes on screen without asking the shopper anything.

    This is what removed S3's feedback-capture prerequisite. The serving
    system knows what it just showed and it owns the catalogue, so once the
    request is parsed into slots and values it can say which of the ten
    satisfy it. ``wanted`` is that parse; ``rows`` is the catalogue.

    ``sharp`` narrows *disliked* to shoes carrying the value the shopper is
    moving away from -- the base item's own value in the slot they asked to
    change -- rather than everything that fails the request. It is more
    precise and **measurably worse**, so it is off by default: on held-out it
    scored cons@10 -0.005 [-0.010, +0.000] against the blunt rule and
    -0.005 [-0.010, -0.000] on clean@10, the metric it was built for. It
    marks 2.6 shoes a turn against 3.8, and the smaller set makes a noisier
    centroid; precision about *which* shoes costs more than it buys. It won
    on dev and lost on held-out, which is the only reason it is not enabled
    (D47).
    """
    if not wanted:
        return [], []
    old = {slot: slot_values(base_row, slot) for slot in wanted} if sharp else {}

    liked: list[str] = []
    disliked: list[str] = []
    for item_id in shown:
        row = rows.get(item_id)
        if row is None:
            continue
        if all(satisfies(row, slot, [value]) for slot, value in wanted.items()):
            liked.append(item_id)
        elif not sharp or any(
            values and satisfies(row, slot, values) for slot, values in old.items()
        ):
            disliked.append(item_id)
    return liked, disliked


def centroid(index: ImageIndex, item_ids: Sequence[str]) -> np.ndarray | None:
    """Mean of the item vectors, or ``None`` when none of them are indexed.

    Unknown ids are skipped rather than raising: a session can carry an item
    the current index does not hold -- a different checkpoint, a rebuilt
    index -- and losing one opinion is better than losing the turn.
    """
    vectors = []
    for item_id in item_ids:
        try:
            vectors.append(index.vector_for(item_id))
        except KeyError:
            continue
    if not vectors:
        return None
    return np.mean(vectors, axis=0, dtype=np.float32)


def rocchio(
    index: ImageIndex,
    query: RelevanceQuery,
    beta: float = DEFAULT_BETA,
    gamma: float = DEFAULT_GAMMA,
) -> np.ndarray:
    """Move the query toward what was liked and away from what was not.

    With no feedback this returns the query unchanged rather than raising,
    because "the shopper has not judged anything yet" is the normal state of
    turn one, not an error.
    """
    moved = np.asarray(query.query, dtype=np.float32).reshape(-1)
    if beta < 0 or gamma < 0:
        raise ValueError(f"beta and gamma must be non-negative, got {beta} and {gamma}")

    liked = centroid(index, query.liked) if beta else None
    if liked is not None:
        moved = moved + beta * liked
    disliked = centroid(index, query.disliked) if gamma else None
    if disliked is not None:
        moved = moved - gamma * disliked

    norm = float(np.linalg.norm(moved))
    if norm == 0.0:
        # The liked and disliked centroids cancelled the query exactly.
        # Vanishingly unlikely, but a zero vector would raise deep inside the
        # index, so say where it came from here instead.
        raise ValueError("Rocchio cancelled to a zero vector; beta and gamma are degenerate here")
    return (moved / norm).astype(np.float32)


class RocchioSearcher:
    """S3 over one index. No encoder and no model call: pure arithmetic."""

    strategy = "s3_rocchio"

    def __init__(
        self,
        index: ImageIndex,
        config: Config | None = None,
        beta: float | None = None,
        gamma: float | None = None,
    ) -> None:
        self.index = index
        self.config = config
        self.beta = DEFAULT_BETA if beta is None else beta
        self.gamma = DEFAULT_GAMMA if gamma is None else gamma

    def search(
        self,
        query: RelevanceQuery,
        top_k: int = 10,
        exclude: Sequence[str] = (),
        exclude_disliked: bool = True,
    ) -> SearchResult:
        """Re-rank against the feedback.

        Rejected shoes are excluded by default. The subtraction pushes away
        from them but does not guarantee they fall out of the top ten, and
        showing a shopper the shoe they just rejected is the one outcome that
        makes the feature look broken whatever the metrics say. The probe
        measured both ways (``s3_neg`` against ``s3_neg_excl``) so the choice
        is recorded rather than assumed.
        """
        moved = rocchio(self.index, query, beta=self.beta, gamma=self.gamma)
        excluded = list(exclude)
        if exclude_disliked:
            excluded.extend(query.disliked)
        return self.index.search_vector(
            moved, top_k=top_k, exclude=excluded, strategy=self.strategy
        )
