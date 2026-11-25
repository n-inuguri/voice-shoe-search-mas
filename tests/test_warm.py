"""Warming the text encoder before a shopper arrives.

The encoder is a ``cached_property`` that loads on first use, which put a
measured 5,136 ms inside the first ``search_text`` of any process against 7-8
ms for every later one. Every first-turn latency number the M2 pilot reports
would carry that load unless it is paid at startup instead.

These tests never load a real checkpoint. A ``cached_property`` stores its
value in the instance ``__dict__`` under its own name, so writing that key
pre-empts the real loader: the test proves the *caching and warming* contract
without a 600 MB download. The cost of that trick is that it depends on how
``cached_property`` stores things, so ``test_cached_property_is_still_what_we
_think_it_is`` pins the assumption separately -- if a future Python changes it,
one named test fails instead of every test here silently passing for the wrong
reason.
"""

from __future__ import annotations

import numpy as np
import pytest

from shoesearch.agents.tools import CatalogueTools
from shoesearch.config import Config, ModelSpec
from shoesearch.retrieval.compose import ComposedSearcher
from shoesearch.retrieval.search import WARM_TEXT, ImageIndex, TextToImageSearcher
from shoesearch.tracing import SpanKind, Tracer

DIM = 8


class CountingEncoder:
    """Stands in for a ClipEncoder, and records what it was asked to encode."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def encode_texts(self, texts, batch_size: int = 256) -> np.ndarray:  # noqa: ANN001, ARG002
        self.calls.append(list(texts))
        rng = np.random.default_rng(len(self.calls))
        vectors = rng.normal(size=(len(texts), self.dim)).astype(np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def make_index(count: int = 20) -> ImageIndex:
    rng = np.random.default_rng(17)
    vectors = rng.normal(size=(count, DIM)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return ImageIndex(vectors, [f"item-{i:03d}" for i in range(count)], model="test")


def make_searcher() -> tuple[TextToImageSearcher, CountingEncoder]:
    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    searcher = TextToImageSearcher(make_index(), spec, Config())
    encoder = CountingEncoder()
    searcher.__dict__["encoder"] = encoder  # pre-empt the real, heavy loader
    return searcher, encoder


@pytest.fixture
def searcher() -> tuple[TextToImageSearcher, CountingEncoder]:
    return make_searcher()


# --- the assumption the rest of this file rests on --------------------------


def test_cached_property_is_still_what_we_think_it_is() -> None:
    """``encoder`` must be cached in ``__dict__`` under its own name.

    Every other test here pre-loads that key instead of a real checkpoint, and
    ``is_warm`` reads it. If this breaks, those tests would quietly stop
    testing anything.
    """
    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    fresh = TextToImageSearcher(make_index(), spec, Config())
    assert "encoder" not in fresh.__dict__
    fresh.__dict__["encoder"] = CountingEncoder()
    assert fresh.encoder is fresh.__dict__["encoder"]


# --- warming ----------------------------------------------------------------


def test_a_fresh_searcher_is_cold() -> None:
    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    assert TextToImageSearcher(make_index(), spec, Config()).is_warm is False


def test_is_warm_does_not_itself_load_the_encoder() -> None:
    """Asking the question must not cause the thing it asks about.

    ``is_warm`` reads the cache; touching ``self.encoder`` to find out would
    load a real checkpoint and make the property a trap.
    """
    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    fresh = TextToImageSearcher(make_index(), spec, Config())
    for _ in range(3):
        assert fresh.is_warm is False
    assert "encoder" not in fresh.__dict__


def test_warming_takes_a_cold_searcher_to_warm(monkeypatch: pytest.MonkeyPatch) -> None:
    """The actual transition, through the real ``cached_property``.

    Patching ``ClipEncoder`` rather than pre-filling ``__dict__`` means the
    production loader path runs: ``warm()`` resolves the property, the property
    constructs an encoder, and the cache fills as a side effect. That is the
    behaviour callers depend on, and pre-filling the cache cannot show it.
    """
    built: list[str] = []

    def fake_clip_encoder(spec, device="auto", precision="fp32"):  # noqa: ANN001, ANN202, ARG001
        built.append(spec.label)
        return CountingEncoder()

    monkeypatch.setattr(
        "shoesearch.retrieval.encoders.ClipEncoder", fake_clip_encoder, raising=True
    )

    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    search = TextToImageSearcher(make_index(), spec, Config())
    assert search.is_warm is False
    assert built == []

    search.warm()

    assert search.is_warm is True
    assert built == ["test"], "the encoder should be constructed exactly once"

    search.warm()
    assert built == ["test"], "warming again must reuse the cached encoder"


def test_warming_encodes_exactly_one_throwaway_query(searcher) -> None:  # noqa: ANN001
    """One query, not zero: constructing alone leaves the per-shape kernel
    compilation to the shopper's first turn."""
    search, encoder = searcher
    search.warm()
    assert encoder.calls == [[WARM_TEXT]]


def test_warming_uses_the_single_query_shape_a_real_turn_uses(searcher) -> None:  # noqa: ANN001
    """MPS compiles a kernel per token-tensor shape, so the warm-up only helps
    if it uses the shape an online turn actually produces. ``search`` always
    encodes exactly one string."""
    search, encoder = searcher
    search.warm()
    search.search("black leather boots", top_k=3)
    assert [len(call) for call in encoder.calls] == [1, 1]


def test_warming_returns_a_duration(searcher) -> None:  # noqa: ANN001
    search, _ = searcher
    assert search.warm() >= 0.0


def test_warming_twice_is_harmless(searcher) -> None:  # noqa: ANN001
    """Idempotent: a second call finds the encoder cached and just encodes."""
    search, encoder = searcher
    search.warm()
    search.warm()
    assert encoder.calls == [[WARM_TEXT], [WARM_TEXT]]
    assert search.is_warm is True


def test_a_warmed_searcher_still_searches_normally(searcher) -> None:  # noqa: ANN001
    search, _ = searcher
    search.warm()
    result = search.search("ankle boots", top_k=5)
    assert len(result) == 5
    assert result.strategy == "text_to_image"


# --- the composed searcher holds its own encoder ----------------------------


def test_composed_searcher_warms_independently() -> None:
    """A ComposedSearcher built beside a TextToImageSearcher has its *own*
    encoder, so warming one does not warm the other. Worth pinning: it is an
    easy and expensive thing to assume wrongly."""
    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    index = make_index()
    search = TextToImageSearcher(index, spec, Config())
    composed = ComposedSearcher(index, spec, Config(), alpha=3.0)
    search.__dict__["encoder"] = CountingEncoder()

    search.warm()
    assert search.is_warm is True
    assert composed.is_warm is False

    composed.__dict__["encoder"] = CountingEncoder()
    composed.warm()
    assert composed.is_warm is True


# --- the traced entry point -------------------------------------------------


def make_tools(tracer: Tracer) -> tuple[CatalogueTools, CountingEncoder]:
    search, encoder = make_searcher()
    tools = CatalogueTools(search.index, search, Config(), tracer=tracer)
    return tools, encoder


def test_warming_the_tools_leaves_one_encoder_not_two() -> None:
    """The counterpart to the independence test above, at the tools level.

    Both searchers cache their own encoder lazily, and V3 is the first
    architecture to call both. Left alone that means paying the ~5.9 s CLIP
    load twice, holding two copies resident, and -- worst of the three -- the
    second load landing inside whichever turn first chose S1. So ``warm()``
    hands the composed searcher the encoder it just built.
    """
    tools, encoder = make_tools(Tracer())
    assert tools.composed.is_warm is False, "lazy until something asks"

    tools.warm()

    assert tools.composed.is_warm is True, "S1 would have loaded CLIP inside a turn"
    assert tools.composed.encoder is tools.searcher.encoder is encoder


def test_composed_search_goes_through_the_tools_and_is_traced() -> None:
    """S1 had no caller outside the alpha sweep until V3.

    M1 measured it as roughly doubling both baselines, which is why the
    project calls refinement the mechanism rather than a feature -- and no
    architecture could reach it. The base item is excluded, so a strategy that
    ignored the feedback could not score by returning the shoe it started
    from.
    """
    tracer = Tracer()
    tools, _ = make_tools(tracer)
    tools.warm()

    result = tools.search_composed("item-003", "in suede", top_k=5)

    assert len(result) == 5
    assert "item-003" not in [hit.item_id for hit in result.hits], "the base item came back"
    assert result.strategy == "s1_composition"

    spans = [s for s in tracer.spans if s.name == "tool.search_composed"]
    assert len(spans) == 1
    assert spans[0].kind is SpanKind.TOOL
    assert spans[0].attributes["tool.strategy"] == "s1_composition"
    assert spans[0].attributes["tool.alpha"] == tools.composed.alpha


def test_warming_emits_a_span_so_the_cost_is_visible_not_merely_absent() -> None:
    """A trace must *show* the load moved to startup.

    Without a span, a warmed run and a run where the encoder somehow never
    loaded look identical: both have a fast first search. The span is what
    makes those two distinguishable.
    """
    tracer = Tracer()
    tools, _ = make_tools(tracer)
    tools.warm()

    spans = [s for s in tracer.spans if s.name == "encoder.warm"]
    assert len(spans) == 1
    assert spans[0].kind is SpanKind.INTERNAL
    assert spans[0].attributes["encoder.model"] == "test"
    assert "encoder.warm_s" in spans[0].attributes


def test_the_warm_span_is_not_inside_a_turn() -> None:
    """The whole point is that this cost sits outside any turn, so it must be
    a root span when warming happens at startup."""
    tracer = Tracer()
    tools, _ = make_tools(tracer)
    tools.warm()
    span = next(s for s in tracer.spans if s.name == "encoder.warm")
    assert span.parent_id is None


def test_a_search_after_warming_carries_no_encoder_load() -> None:
    """The regression this whole change exists to prevent: after warming, the
    first ``tool.search_text`` span must not contain the encoder build."""
    tracer = Tracer()
    tools, encoder = make_tools(tracer)
    tools.warm()
    encoder.calls.clear()

    tools.search_text("black leather ankle boots", top_k=5)

    search_span = next(s for s in tracer.spans if s.name == "tool.search_text")
    warm_span = next(s for s in tracer.spans if s.name == "encoder.warm")
    assert search_span.parent_id is None
    assert warm_span.end_time <= search_span.start_time
    assert encoder.calls == [["black leather ankle boots"]]


def test_tools_report_warmth_by_delegating_to_the_searcher() -> None:
    """``CatalogueTools.is_warm`` must reflect the searcher, not a flag of its
    own that could drift out of step with the thing it describes."""
    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    index = make_index()
    search = TextToImageSearcher(index, spec, Config())
    tools = CatalogueTools(index, search, Config(), tracer=Tracer())

    assert tools.is_warm is False
    search.__dict__["encoder"] = CountingEncoder()
    assert tools.is_warm is True


def test_the_composed_span_records_which_shoe_it_composed_from() -> None:
    """The base item is V3's actual decision, and it went unrecorded.

    V3's first pilot lost three hard-target sessions by composing from an
    early wrong result, and the traces could not say which shoe each search
    started from -- so the mechanism had to be read out of the code instead of
    off the run. A strategy whose input is invisible cannot be debugged.
    """
    tracer = Tracer()
    tools, _ = make_tools(tracer)
    tools.warm()

    tools.search_composed("item-003", "in suede", top_k=5, exclude=["item-001"])

    span = next(s for s in tracer.spans if s.name == "tool.search_composed")
    assert span.attributes["tool.base_item"] == "item-003"
    assert span.attributes["tool.excluded"] == 1
