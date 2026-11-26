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

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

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
