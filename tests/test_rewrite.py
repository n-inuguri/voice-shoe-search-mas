"""S2, the LLM rewrite: the strong text baseline S1 has to beat.

What is pinned here is the contract the comparison depends on, not the
plumbing. S1 and S2 answer the same question -- "that one, but in suede" --
by different routes, so a fair comparison needs them to agree on the things
that are not the strategy: the base item is excluded, the result names itself,
and a model that says nothing degrades to a *known* baseline rather than to
nothing.

No model and no checkpoint are loaded. The encoder is pre-empted in the
instance ``__dict__`` the same way ``test_warm`` does it, and the rewrite goes
through a ``FakeLLM``.
"""

from __future__ import annotations

import numpy as np
import pytest

from shoesearch.config import Config, ModelSpec
from shoesearch.llm.router import FakeLLM, ModelRouter
from shoesearch.retrieval.compose import ComposedQuery
from shoesearch.retrieval.rewrite import REWRITE_PROMPT, RewriteSearcher, describe
from shoesearch.retrieval.search import ImageIndex, TextToImageSearcher
from shoesearch.tracing import SpanKind, Tracer

DIM = 8
REWRITTEN = "a women's suede ankle boot with a zipper"

ATTRIBUTES = {
    "item-003": {
        "gender": ["Women"],
        "sub_category": "Ankle",
        "category": "Boots",
        "material": ["Leather"],
        "closure": ["Zipper"],
    }
}


class CountingEncoder:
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


def build(
    reply: str = REWRITTEN, tracer: Tracer | None = None
) -> tuple[RewriteSearcher, CountingEncoder, ModelRouter]:
    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    searcher = TextToImageSearcher(make_index(), spec, Config())
    encoder = CountingEncoder()
    searcher.__dict__["encoder"] = encoder
    router = ModelRouter(
        {"retrieval": FakeLLM(responses=[reply], name="fake-rewriter")},
        default="retrieval",
        tracer=tracer,
    )
    rewriter = RewriteSearcher(
        searcher, router, lambda ids: {i: ATTRIBUTES.get(i, {}) for i in ids}
    )
    return rewriter, encoder, router


# --- the rewrite itself -----------------------------------------------------


def test_the_model_is_shown_the_base_attributes_and_the_feedback() -> None:
    """S2's whole claim over the text-only baseline is that it knows what kind
    of shoe is being refined. If the attributes never reach the prompt, S2 is
    text-only wearing a model call."""
    rewriter, _, router = build()

    rewriter.rewrite("item-003", "but in suede")

    prompt = router.backend("retrieval").prompts[0]
    assert "but in suede" in prompt
    assert "Leather" in prompt and "Ankle" in prompt and "Women" in prompt


def test_an_empty_rewrite_falls_back_to_the_feedback_and_is_counted() -> None:
    """Degrading to the text-only degenerate case is recoverable; degrading
    silently is not. The count is what stops a broken S2 being read as a weak
    S1."""
    rewriter, _, _ = build(reply="   ")

    assert rewriter.rewrite("item-003", "but in suede") == "but in suede"
    assert rewriter.fallbacks == 1


def test_an_item_with_no_recorded_attributes_still_produces_a_prompt() -> None:
    """6 of 50,066 images have no metadata row, and heel height is missing for
    40% of the catalogue. An unknown base must not crash the strategy."""
    rewriter, _, router = build()
    rewriter.rewrite("item-999", "but in suede")
    assert "no attributes recorded" in router.backend("retrieval").prompts[0]


def test_describe_drops_empty_slots_rather_than_printing_blanks() -> None:
    """An attribute shown as absent is still an attribute mentioned, and this
    catalogue has absences at a rate that would put blanks in front of the
    model constantly -- which invites it to invent values."""
    text = describe({"gender": ["Women"], "material": [], "closure": None, "toe_style": ""})
    assert "gender: Women" in text
    assert "material" not in text and "closure" not in text and "toe style" not in text


def test_the_prompt_asks_for_one_short_line() -> None:
    """CLIP's text encoder truncates at 77 tokens, so a model that writes a
    paragraph loses the end of its own query silently."""
    assert "One short line" in REWRITE_PROMPT
    assert "20 words" in REWRITE_PROMPT


# --- the contract the S1 comparison depends on ------------------------------


def test_the_base_item_is_excluded_like_s1_excludes_it() -> None:
    """The failure this query set exists to expose: a rewrite that restates
    the base item's attributes and drops the feedback would return the base
    item at rank 1 and score as a success."""
    rewriter, _, _ = build()

    result = rewriter.search(ComposedQuery("item-003", "but in suede"), top_k=5)

    assert "item-003" not in result.item_ids
    assert len(result.hits) == 5


def test_the_result_names_itself_s2_not_text_to_image() -> None:
    """The strategy is the thing being compared. A result that cannot say
    which strategy produced it is useless in the analysis, and S2 runs through
    the ordinary text searcher, which would otherwise label it text_to_image."""
    rewriter, _, _ = build()
    result = rewriter.search(ComposedQuery("item-003", "but in suede"), top_k=5)
    assert result.strategy == "s2_rewrite"


def test_the_description_actually_searched_is_the_rewrite_not_the_feedback() -> None:
    """Otherwise S2 would be the text-only baseline with an extra model call,
    and would score like it."""
    rewriter, encoder, _ = build()
    rewriter.search(ComposedQuery("item-003", "but in suede"), top_k=5)
    assert encoder.calls == [[REWRITTEN]]
    assert rewriter.last_rewrite == REWRITTEN


def test_caller_supplied_exclusions_survive_alongside_the_base_item() -> None:
    """The architectures pass the critic's rejected list as ``exclude``; losing
    it here would let a rejected shoe come straight back."""
    rewriter, _, _ = build()
    result = rewriter.search(
        ComposedQuery("item-003", "but in suede"), top_k=5, exclude=["item-001", "item-002"]
    )
    assert not {"item-001", "item-002", "item-003"} & set(result.item_ids)


def test_the_base_item_can_be_kept_when_a_caller_asks() -> None:
    """``include_base`` exists on ComposedSearcher; S2 must agree, or the two
    cannot be run over one query set by one harness."""
    rewriter, _, _ = build()
    result = rewriter.search(
        ComposedQuery("item-003", "but in suede"), top_k=20, include_base=True
    )
    assert "item-003" in result.item_ids


# --- cost, which is the point of the comparison -----------------------------


def test_one_model_call_per_query_and_it_goes_through_the_router() -> None:
    """S1 is one encode; S2 is a model call plus an encode. Every call through
    the router is what makes that cost visible in the trace and the rollup."""
    tracer = Tracer()
    rewriter, _, router = build(tracer=tracer)

    rewriter.search(ComposedQuery("item-003", "but in suede"), top_k=5)

    assert router.call_count == 1
    assert [c.purpose for c in router.calls] == ["s2_rewrite"]
    spans = [s for s in tracer.spans if s.kind is SpanKind.MODEL]
    assert len(spans) == 1


def test_search_many_runs_one_model_call_per_query() -> None:
    """400 pairs is 400 calls and roughly ten minutes. The evaluation needs
    that to be true and predictable, not batched behind our backs."""
    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    searcher = TextToImageSearcher(make_index(), spec, Config())
    searcher.__dict__["encoder"] = CountingEncoder()
    router = ModelRouter(
        {"retrieval": FakeLLM(responses=[REWRITTEN] * 3, name="fake")},
        default="retrieval",
        tracer=None,
    )
    rewriter = RewriteSearcher(
        searcher, router, lambda ids: {i: ATTRIBUTES.get(i, {}) for i in ids}
    )

    seen: list[tuple[int, int]] = []
    results = rewriter.search_many(
        [ComposedQuery("item-003", f"but in suede {n}") for n in range(3)],
        top_k=5,
        on_progress=lambda done, total: seen.append((done, total)),
    )

    assert len(results) == 3
    assert router.call_count == 3
    assert seen == [(1, 3), (2, 3), (3, 3)], "a ten-minute run that prints nothing looks hung"


def test_warmth_is_the_searcher_s_warmth() -> None:
    """S2 holds no encoder of its own, so reporting a separate warmth would be
    a flag that could drift from the thing it describes."""
    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    searcher = TextToImageSearcher(make_index(), spec, Config())
    router = ModelRouter({"retrieval": FakeLLM(responses=["x"])}, default="retrieval")
    rewriter = RewriteSearcher(searcher, router, lambda ids: {})

    assert rewriter.is_warm is False
    searcher.__dict__["encoder"] = CountingEncoder()
    assert rewriter.is_warm is True


# --- reachable from an architecture -----------------------------------------


def make_tools(with_rewriter: bool, tracer: Tracer | None = None):  # noqa: ANN201
    from shoesearch.agents.tools import CatalogueTools

    spec = ModelSpec(label="test", open_clip_model="ViT-B-16")
    index = make_index()
    searcher = TextToImageSearcher(index, spec, Config())
    searcher.__dict__["encoder"] = CountingEncoder()
    rewriter = None
    if with_rewriter:
        router = ModelRouter(
            {"retrieval": FakeLLM(responses=[REWRITTEN], name="fake")}, default="retrieval"
        )
        rewriter = RewriteSearcher(
            searcher, router, lambda ids: {i: ATTRIBUTES.get(i, {}) for i in ids}
        )
    return CatalogueTools(
        index, searcher, Config(), tracer=tracer or Tracer(), rewriter=rewriter
    )


def test_s2_is_reachable_through_the_shared_tools_and_is_traced() -> None:
    """Every strategy an architecture can choose has to arrive the same way.
    S1 spent all of M1 and most of M2 with no caller outside the alpha sweep,
    which is how 'the mechanism the project rests on' went unreachable."""
    tracer = Tracer()
    tools = make_tools(with_rewriter=True, tracer=tracer)

    result = tools.search_rewritten("item-003", "but in suede", top_k=5)

    assert result.strategy == "s2_rewrite"
    assert "item-003" not in result.item_ids
    span = next(s for s in tracer.spans if s.name == "tool.search_rewritten")
    assert span.kind is SpanKind.TOOL
    assert span.attributes["tool.base_item"] == "item-003"
    assert span.attributes["tool.rewrite"] == REWRITTEN


def test_s2_without_a_rewriter_raises_rather_than_quietly_doing_s1() -> None:
    """A strategy that silently became a different strategy is the worst
    possible failure for a comparison whose whole subject is which strategy
    ran."""
    tools = make_tools(with_rewriter=False)
    with pytest.raises(RuntimeError, match="RewriteSearcher"):
        tools.search_rewritten("item-003", "but in suede")


def test_the_prompt_demands_replacement_not_addition() -> None:
    """The defect the first 400-pair run exposed, found by reading rewrites.

    Asked for a zipper on a pull-on boot, the model wrote "pull-on closure
    with a zipper"; asked for lace-up, "lace-up closure, pull-on style". The
    contradiction goes straight into the embedding. ``old@10`` is the metric
    that catches it -- S2 scored 0.448 there against S1's 0.408, worse at
    leaving the old value behind -- and no aggregate said why.
    """
    assert "replacing" in REWRITE_PROMPT
    assert "not by adding" in REWRITE_PROMPT
    assert '"but" or "instead"' in REWRITE_PROMPT, "the model echoed 'but X instead'"
