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

    def __init__(self, index: ImageIndex, searcher: TextToImageSearcher, config: Config) -> None:
        self.index = index
        self.searcher = searcher
        self.config = config

    @classmethod
    def for_model(cls, config: Config, spec: ModelSpec) -> CatalogueTools:
        index = ImageIndex.for_model(config, spec)
        return cls(index, TextToImageSearcher(index, spec, config), config)

    def search_text(self, text: str, top_k: int = 10, exclude: Sequence[str] = ()) -> SearchResult:
        return self.searcher.search(text, top_k=top_k, exclude=exclude)

    def search_similar(self, item_id: str, top_k: int = 10) -> SearchResult:
        return self.index.search_similar(item_id, top_k=top_k)

    def get_item_details(self, item_ids: Sequence[str]) -> dict[str, dict]:
        return fetch_items(self.config, item_ids)
