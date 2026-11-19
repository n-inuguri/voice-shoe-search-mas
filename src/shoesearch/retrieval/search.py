"""Retrieval over the image index: text to image, and image to image.

These are the shared retrieval tools every architecture (V0 to V4) calls, so
they stay framework-free and return plain dataclasses.

Scores are inner products of L2-normalised vectors, i.e. cosine similarity.
They are comparable *within* one index and one query modality. They are not
comparable across modalities (the modality gap puts text and image vectors in
offset regions of the shared space) and not across models. Anything that
combines two rankings must fuse on ranks, not scores.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from shoesearch.catalogue.db import open_catalogue
from shoesearch.config import Config, ModelSpec
from shoesearch.retrieval.embed import ITEM_IDS_FILE, MANIFEST_FILE, VECTORS_FILE

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchHit:
    item_id: str
    score: float
    rank: int

    def __repr__(self) -> str:  # keeps test failures readable
        return f"SearchHit({self.item_id!r}, score={self.score:.4f}, rank={self.rank})"


@dataclass(frozen=True)
class SearchResult:
    """A ranked list, plus enough context to trace where it came from."""

    hits: list[SearchHit]
    model: str
    strategy: str

    @property
    def item_ids(self) -> list[str]:
        return [hit.item_id for hit in self.hits]

    def rank_of(self, item_id: str) -> int | None:
        """1-based rank, or None if the item is not in this result."""
        for hit in self.hits:
            if hit.item_id == item_id:
                return hit.rank
        return None

    def __len__(self) -> int:
        return len(self.hits)


class ImageIndex:
    """A loaded set of image vectors with the lookups the tools need.

    FAISS is used when available (flat inner product, as in the architecture);
    a numpy matmul is the fallback. At 50k x 512 both are sub-millisecond, so
    the fallback costs nothing but removes a hard dependency.
    """

    def __init__(
        self,
        vectors: np.ndarray,
        item_ids: Sequence[str],
        model: str,
        backend: str = "faiss",
        manifest: dict | None = None,
    ) -> None:
        if vectors.shape[0] != len(item_ids):
            raise ValueError(f"{vectors.shape[0]} vectors for {len(item_ids)} item ids")
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.item_ids = list(item_ids)
        self.model = model
        self.manifest = manifest or {}
        self._positions = {item_id: i for i, item_id in enumerate(self.item_ids)}
        self._backend_name = backend
        self._faiss_index: Any | None = None

        if backend == "faiss":
            try:
                import faiss

                index = faiss.IndexFlatIP(self.vectors.shape[1])
                index.add(self.vectors)
                self._faiss_index = index
            except Exception:  # noqa: BLE001 - the numpy path is equivalent
                logger.warning("faiss unavailable; falling back to numpy exact search")
                self._backend_name = "numpy"

    @classmethod
    def load(cls, index_dir: Path, backend: str = "faiss") -> ImageIndex:
        vectors = np.load(index_dir / VECTORS_FILE)
        item_ids = json.loads((index_dir / ITEM_IDS_FILE).read_text())
        manifest_path = index_dir / MANIFEST_FILE
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        return cls(
            vectors,
            item_ids,
            model=manifest.get("label", index_dir.name),
            backend=backend,
            manifest=manifest,
        )

    @classmethod
    def for_model(cls, config: Config, spec: ModelSpec) -> ImageIndex:
        return cls.load(config.paths.index_dir / spec.label, backend=config.retrieval.backend)

    @property
    def backend(self) -> str:
        return self._backend_name

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def __len__(self) -> int:
        return len(self.item_ids)

    def __contains__(self, item_id: object) -> bool:
        return item_id in self._positions

    def position_of(self, item_id: str) -> int:
        """Row index of an item, for callers that need the raw vectors."""
        try:
            return self._positions[item_id]
        except KeyError:
            raise KeyError(f"{item_id!r} is not in the {self.model} index") from None

    def vector_for(self, item_id: str) -> np.ndarray:
        try:
            return self.vectors[self._positions[item_id]]
        except KeyError:
            raise KeyError(f"{item_id!r} is not in the {self.model} index") from None

    def search_vector(
        self,
        query: np.ndarray,
        top_k: int = 10,
        exclude: Sequence[str] = (),
        strategy: str = "vector",
    ) -> SearchResult:
        """Rank the catalogue against one query vector."""
        query = _as_unit_row(query, self.dim)
        # Over-fetch so exclusions cannot shorten the result below top_k.
        want = min(len(self), top_k + len(exclude))

        if self._faiss_index is not None:
            scores, positions = self._faiss_index.search(query, want)
            scores, positions = scores[0], positions[0]
        else:
            similarities = self.vectors @ query[0]
            positions = np.argpartition(-similarities, min(want - 1, len(self) - 1))[:want]
            positions = positions[np.argsort(-similarities[positions])]
            scores = similarities[positions]

        excluded = set(exclude)
        hits: list[SearchHit] = []
        for score, position in zip(scores, positions, strict=True):
            if position < 0:  # faiss pads with -1 when it runs out
                continue
            item_id = self.item_ids[int(position)]
            if item_id in excluded:
                continue
            hits.append(SearchHit(item_id=item_id, score=float(score), rank=len(hits) + 1))
            if len(hits) == top_k:
                break
        return SearchResult(hits=hits, model=self.model, strategy=strategy)

    def search_similar(
        self,
        item_id: str,
        top_k: int = 10,
        include_self: bool = False,
    ) -> SearchResult:
        """Image to image: the catalogue's nearest neighbours to one item.

        The query item is excluded by default: it is always its own best match
        at score 1.0, which is never a useful thing to show a shopper.
        """
        query = self.vector_for(item_id)
        exclude = () if include_self else (item_id,)
        return self.search_similar_vector(query, top_k=top_k, exclude=exclude)

    def search_similar_vector(
        self,
        query: np.ndarray,
        top_k: int = 10,
        exclude: Sequence[str] = (),
    ) -> SearchResult:
        return self.search_vector(query, top_k=top_k, exclude=exclude, strategy="image_to_image")


#: The throwaway query used to warm a text encoder. Content is irrelevant;
#: only the resulting token tensor shape matters, so it is kept short.
WARM_TEXT = "a shoe"


class TextToImageSearcher:
    """Text to image over one index, using that index's own text encoder.

    The encoder is loaded lazily and only when a query must actually be
    embedded, so tests and tools that pass vectors never pay for it. Anything
    serving a shopper should therefore call :meth:`warm` at startup, or the
    first shopper of the process pays that cost inside their first turn.
    """

    def __init__(self, index: ImageIndex, spec: ModelSpec, config: Config) -> None:
        self.index = index
        self.spec = spec
        self.config = config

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
        """Has the encoder been built yet? Reads the cache without filling it."""
        return "encoder" in self.__dict__

    def warm(self) -> float:
        """Build the text encoder and run one throwaway query. Returns seconds.

        Idempotent: a second call finds the encoder cached and costs a normal
        query.

        **Why a query and not just the constructor.** Measured on an M5 Pro,
        fashion checkpoint, the cold path is three separate costs:

        * building ``ClipEncoder`` and moving weights to MPS -- about 6,900 ms,
        * the first encode at a given token-tensor shape -- 30 to 100 ms,
          because MPS compiles a kernel per shape,
        * every later encode at that shape -- 5 to 8 ms.

        Constructing alone would leave the second cost in the shopper's first
        turn. One query removes it for the ``n = 1`` shape, which is the only
        shape an online turn ever uses: :meth:`search` always encodes exactly
        one string.

        :meth:`search_many` does not benefit. Each new batch size pays its own
        kernel compilation once, so a 2,000-query benchmark pays 30 to 100 ms
        at its first batch and nothing after. That is offline work with no
        latency target, so it is left alone deliberately rather than warmed
        across shapes that would be guesswork anyway.
        """
        started = time.perf_counter()
        self.embed_queries([WARM_TEXT])
        return time.perf_counter() - started

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self.encoder.encode_texts(list(texts))

    def search(self, text: str, top_k: int = 10, exclude: Sequence[str] = ()) -> SearchResult:
        vector = self.embed_queries([text])
        return self.index.search_vector(
            vector, top_k=top_k, exclude=exclude, strategy="text_to_image"
        )

    def search_many(self, texts: Sequence[str], top_k: int = 10) -> list[SearchResult]:
        """Batch form: one encoder pass for many queries, as evaluation needs."""
        vectors = self.embed_queries(texts)
        return [
            self.index.search_vector(vectors[i : i + 1], top_k=top_k, strategy="text_to_image")
            for i in range(len(texts))
        ]


def fetch_items(config: Config, item_ids: Sequence[str]) -> dict[str, dict]:
    """Attribute rows for a result page, keyed by item id."""
    if not item_ids:
        return {}
    placeholders = ",".join("?" * len(item_ids))
    with open_catalogue(config.paths.db_path, read_only=True) as connection:
        rows = connection.execute(
            f"SELECT * FROM items WHERE item_id IN ({placeholders})", tuple(item_ids)
        ).fetchall()
    return {row["item_id"]: dict(row) for row in rows}


def _as_unit_row(query: np.ndarray, dim: int) -> np.ndarray:
    """Coerce a query to a (1, dim) contiguous float32 unit vector."""
    vector = np.asarray(query, dtype=np.float32)
    if vector.ndim == 1:
        vector = vector[None, :]
    if vector.shape != (1, dim):
        raise ValueError(f"expected a query of shape (1, {dim}), got {vector.shape}")
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("cannot search with a zero vector")
    return np.ascontiguousarray(vector / norm, dtype=np.float32)
