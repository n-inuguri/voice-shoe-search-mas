"""Composed retrieval: one catalogue item plus a spoken change (S1).

This is the retrieval mode the whole project turns on. The M1 go/no-go showed
that a median of 125 shoes satisfy a four-attribute description equally well,
so a single description cannot pick one shoe out of this catalogue. What picks
it out is the next turn: "those, but in suede". S1 is the cheapest way to act
on that, and the baseline S2 (LLM rewrite) and S3 (Rocchio) must beat.

    q = normalize(e_img(base) + alpha * e_txt(feedback))          (D5, S1)

**Why alpha has to be tuned rather than reasoned about.** Both terms are unit
vectors, so alpha looks like a plain mixing weight, but it is not. CLIP-style
models leave text and image embeddings in offset cones of the shared space --
the modality gap -- so the sum is not an interpolation between two points in
one neighbourhood. It is a step out of the image cone in a direction whose
useful length is an empirical property of the checkpoint. Hence the sweep in
``eval/alpha_sweep.py`` and the two degenerate cases it is read against:

* ``alpha = 0`` is pure image-to-image: the feedback is ignored entirely.
* ``alpha -> inf`` is pure text-to-image on the feedback alone: the base item
  is ignored entirely.

A composition strategy only earns its place by beating both. Returning the
base item's neighbours while claiming to have acted on the feedback is the
specific failure this file exists to make measurable.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from shoesearch.config import Config, ModelSpec
from shoesearch.retrieval.search import WARM_TEXT, ImageIndex, SearchResult


@dataclass(frozen=True)
class ComposedQuery:
    """A base item and the change the shopper asked for."""

    base_item_id: str
    feedback: str

    def __post_init__(self) -> None:
        if not self.feedback.strip():
            raise ValueError("composed query needs feedback text")


def compose_s1(
    base_vector: np.ndarray,
    feedback_vector: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """``normalize(base + alpha * feedback)``, both inputs assumed unit length.

    ``alpha = 0`` returns the base direction unchanged, which is what makes
    the image-to-image degenerate case fall out of the same code path rather
    than a separate one that could drift from it.
    """
    if alpha < 0:
        raise ValueError(f"alpha must be non-negative, got {alpha}")

    base = np.asarray(base_vector, dtype=np.float32).reshape(-1)
    feedback = np.asarray(feedback_vector, dtype=np.float32).reshape(-1)
    if base.shape != feedback.shape:
        raise ValueError(f"shape mismatch: base {base.shape} vs feedback {feedback.shape}")

    combined = base + alpha * feedback
    norm = float(np.linalg.norm(combined))
    if norm == 0.0:
        # base == -alpha * feedback exactly. Vanishingly unlikely, but a zero
        # vector would raise deep inside the index, so say why here instead.
        raise ValueError("composition cancelled to a zero vector; alpha is degenerate here")
    return (combined / norm).astype(np.float32)


class ComposedSearcher:
    """S1 over one index, sharing that index's text encoder.

    The encoder is loaded lazily, so a caller that supplies its own feedback
    vectors (tests, the alpha sweep) never pays to load a CLIP model.
    """

    strategy = "s1_composition"

    def __init__(
        self,
        index: ImageIndex,
        spec: ModelSpec,
        config: Config,
        alpha: float | None = None,
    ) -> None:
        self.index = index
        self.spec = spec
        self.config = config
        self.alpha = config.retrieval.compose_alpha if alpha is None else alpha

    @cached_property
    def encoder(self):  # noqa: ANN201 - a ClipEncoder, imported lazily
        from shoesearch.retrieval.encoders import ClipEncoder

        return ClipEncoder(
            self.spec,
            device=self.config.embedding.device,
            precision=self.config.embedding.precision,
        )

    @property
    def is_warm(self) -> bool:
        return "encoder" in self.__dict__

    def warm(self) -> float:
        """Build the text encoder and run one throwaway encode. Returns seconds.

        Same reasoning as ``TextToImageSearcher.warm``; see that docstring for
        the three costs this removes. Note that a ``ComposedSearcher`` built
        alongside a searcher holds its *own* encoder, so warming one does not
        warm the other.
        """
        started = time.perf_counter()
        self.embed_feedback([WARM_TEXT])
        return time.perf_counter() - started

    def embed_feedback(self, texts: Sequence[str]) -> np.ndarray:
        return self.encoder.encode_texts(list(texts))

    def compose_vector(
        self,
        base_item_id: str,
        feedback_vector: np.ndarray,
        alpha: float | None = None,
    ) -> np.ndarray:
        base = self.index.vector_for(base_item_id)
        return compose_s1(base, feedback_vector, self.alpha if alpha is None else alpha)

    def search(
        self,
        query: ComposedQuery,
        top_k: int = 10,
        alpha: float | None = None,
        exclude: Sequence[str] = (),
        include_base: bool = False,
    ) -> SearchResult:
        """Search for the base item changed as the feedback asks.

        The base item is excluded by default. It sits at the top of its own
        neighbourhood, so leaving it in would let a strategy that ignored the
        feedback entirely still look like it had returned a relevant result.
        """
        feedback_vector = self.embed_feedback([query.feedback])[0]
        composed = self.compose_vector(query.base_item_id, feedback_vector, alpha)
        excluded = list(exclude)
        if not include_base:
            excluded.append(query.base_item_id)
        return self.index.search_vector(
            composed, top_k=top_k, exclude=excluded, strategy=self.strategy
        )

    def search_many(
        self,
        queries: Sequence[ComposedQuery],
        top_k: int = 10,
        alpha: float | None = None,
        include_base: bool = False,
    ) -> list[SearchResult]:
        """Batch form: one encoder pass for the whole set, as the sweep needs."""
        if not queries:
            return []
        vectors = self.embed_feedback([q.feedback for q in queries])
        return [
            self.index.search_vector(
                self.compose_vector(query.base_item_id, vectors[i], alpha),
                top_k=top_k,
                exclude=() if include_base else (query.base_item_id,),
                strategy=self.strategy,
            )
            for i, query in enumerate(queries)
        ]
