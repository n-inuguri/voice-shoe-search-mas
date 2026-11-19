"""Shared retrieval tools.

Every architecture calls these, not the index directly. One implementation of
search means a difference between V0 and V4 is a difference in orchestration,
never a difference in how retrieval was wired.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from shoesearch.config import Config, ModelSpec
from shoesearch.retrieval.search import (
    ImageIndex,
    SearchResult,
    TextToImageSearcher,
    fetch_items,
)
from shoesearch.tracing import NullTracer, SpanKind, Tracer


@runtime_checkable
class SearchTools(Protocol):
    """The retrieval surface available to an architecture."""

    def search_text(self, text: str, top_k: int = 10, exclude: Sequence[str] = ()) -> SearchResult:
        """Text to image."""
        ...

    def search_similar(self, item_id: str, top_k: int = 10) -> SearchResult:
        """Image to image."""
        ...

    def get_item_details(self, item_ids: Sequence[str]) -> dict[str, dict]:
        """Ground-truth attributes. Read only: the critic uses this."""
        ...


class CatalogueTools:
    """The real implementation, over a loaded index and the SQLite store."""

    def __init__(
        self,
        index: ImageIndex,
        searcher: TextToImageSearcher,
        config: Config,
        tracer: Tracer | None = None,
    ) -> None:
        self.index = index
        self.searcher = searcher
        self.config = config
        #: One span per tool call (D10). Retrieval is sub-millisecond, so
        #: these spans mostly serve to prove it is not the slow part.
        self.tracer: Tracer = tracer or NullTracer()

    @classmethod
    def for_model(
        cls, config: Config, spec: ModelSpec, tracer: Tracer | None = None
    ) -> CatalogueTools:
        index = ImageIndex.for_model(config, spec)
        return cls(index, TextToImageSearcher(index, spec, config), config, tracer=tracer)

    def warm(self) -> float:
        """Load the text encoder before any shopper arrives. Returns seconds.

        Anything that serves a turn calls this at startup. Without it the first
        ``search_text`` of the process carries the whole encoder load: measured
        at 5,136 ms against 7-8 ms for every later search, which would land
        inside the first turn and distort every first-turn latency number the
        M2 pilot reports.

        It emits its own span, so a trace *shows* the cost moved to startup
        rather than merely not showing it inside the turn. An absent
        ``encoder.warm`` span and a 5-second first search are then
        distinguishable from a warm one, which a disappearing cost would not
        be.
        """
        with self.tracer.span(
            "encoder.warm",
            SpanKind.INTERNAL,
            **{"encoder.model": self.searcher.spec.label, "encoder.was_warm": self.is_warm},
        ) as span:
            elapsed = self.searcher.warm()
            span.set(**{"encoder.warm_s": elapsed})
            return elapsed

    @property
    def is_warm(self) -> bool:
        return self.searcher.is_warm

    def search_text(self, text: str, top_k: int = 10, exclude: Sequence[str] = ()) -> SearchResult:
        with self.tracer.span("tool.search_text", SpanKind.TOOL, **{"tool.top_k": top_k}) as span:
            result = self.searcher.search(text, top_k=top_k, exclude=exclude)
            span.set(**{"tool.results": len(result), "tool.strategy": result.strategy})
            return result

    def search_similar(self, item_id: str, top_k: int = 10) -> SearchResult:
        with self.tracer.span(
            "tool.search_similar", SpanKind.TOOL, **{"tool.top_k": top_k}
        ) as span:
            result = self.index.search_similar(item_id, top_k=top_k)
            span.set(**{"tool.results": len(result), "tool.strategy": result.strategy})
            return result

    def get_item_details(self, item_ids: Sequence[str]) -> dict[str, dict]:
        with self.tracer.span(
            "tool.get_item_details", SpanKind.TOOL, **{"tool.items": len(item_ids)}
        ):
            return fetch_items(self.config, item_ids)
