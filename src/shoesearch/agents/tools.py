"""Shared retrieval tools.

Every architecture calls these, not the index directly. One implementation of
search means a difference between V0 and V4 is a difference in orchestration,
never a difference in how retrieval was wired.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from shoesearch.config import Config, ModelSpec
from shoesearch.retrieval.compose import ComposedQuery, ComposedSearcher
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

    def search_composed(
        self, item_id: str, feedback: str, top_k: int = 10, exclude: Sequence[str] = ()
    ) -> SearchResult:
        """One shown shoe, changed as the shopper asked (S1, D5).

        The strategy M1 measured as roughly doubling both baselines, and the
        reason the project calls refinement the mechanism rather than a
        feature. It had no caller outside the alpha sweep until V3: every
        architecture up to V2 refines by running another text search, which
        throws away the shoe the shopper was reacting *to*.
        """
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
        composed: ComposedSearcher | None = None,
    ) -> None:
        self.index = index
        self.searcher = searcher
        self.config = config
        #: S1 over the same index. Built on first use, because tests construct
        #: these tools with no searcher at all to check tracing in isolation.
        self._composed = composed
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
            # One text encoder, not two. ``ComposedSearcher`` loads its own
            # lazily, and its docstring warns that warming a searcher does not
            # warm a composed searcher built beside it. Two CLIP encoders in
            # one process would mean paying the ~5.9 s load twice and holding
            # both resident -- and the second load would land inside whichever
            # turn first chose S1, which is the cold start this project has
            # already moved out of a turn three times.
            self.composed.__dict__["encoder"] = self.searcher.encoder
            span.set(**{"encoder.warm_s": elapsed})
            return elapsed

    @property
    def composed(self) -> ComposedSearcher:
        """S1, sharing this index and (after ``warm()``) its text encoder."""
        if self._composed is None:
            self._composed = ComposedSearcher(self.index, self.searcher.spec, self.config)
        return self._composed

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

    def search_composed(
        self, item_id: str, feedback: str, top_k: int = 10, exclude: Sequence[str] = ()
    ) -> SearchResult:
        with self.tracer.span(
            "tool.search_composed",
            SpanKind.TOOL,
            **{
                "tool.top_k": top_k,
                "tool.alpha": self.composed.alpha,
                # The base item is the whole decision, and it was not recorded.
                # V3's first pilot lost on hard targets by composing from an
                # early wrong result, and the traces could not show which shoe
                # it composed *from* -- so the mechanism had to be inferred
                # from code rather than read off a run.
                "tool.base_item": item_id,
                "tool.excluded": len(tuple(exclude)),
            },
        ) as span:
            result = self.composed.search(
                ComposedQuery(base_item_id=item_id, feedback=feedback),
                top_k=top_k,
                exclude=exclude,
            )
            span.set(**{"tool.results": len(result), "tool.strategy": result.strategy})
            return result

    def get_item_details(self, item_ids: Sequence[str]) -> dict[str, dict]:
        with self.tracer.span(
            "tool.get_item_details", SpanKind.TOOL, **{"tool.items": len(item_ids)}
        ):
            return fetch_items(self.config, item_ids)
