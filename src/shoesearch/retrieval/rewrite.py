"""Rewrite retrieval: one catalogue item plus a spoken change, via the LLM (S2).

The second of the three composition strategies (D5). Where S1 does the work in
embedding space::

    q = normalize(e_img(base) + alpha * e_txt(feedback))          (S1)

S2 does it in words: the model is shown the base item's attributes and what the
shopper said, writes one description of the shoe they now want, and that
description is embedded and searched text to image.

    q = e_txt(rewrite(attributes(base), feedback))                (S2)

**Why this is the comparison S1 needs, and not a strawman.** ``alpha_sweep``
already brackets S1 with two degenerate cases -- alpha=0 ignores the feedback,
text-only ignores the base item -- and both fail for opposite reasons. S2 is
the *strong* text baseline the sweep deliberately left out: it has the base
item's attributes **and** the feedback, so unlike text-only it knows what kind
of shoe is being refined. If S1 cannot beat this, composition in embedding
space is not earning the modality-gap tuning that D5 pays for.

**The asymmetry that makes this interesting.** S2 reads the base item's
*recorded attributes*, so it only knows what the catalogue wrote down -- 63
material facets, and HeelHeight missing for 40% of items. S1 reads the base
item's *image embedding*, which carries everything the photograph shows and
nothing the metadata says. They fail differently, and a fusion is the obvious
third thing to try if neither wins outright.

**Cost.** S1 is one encode. S2 is a model call plus an encode -- on the order
of 1.5 s against 7 ms locally, roughly 200x. A tie on accuracy is therefore a
loss for S2, and the write-up should say so rather than reporting the metrics
alone.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from shoesearch.llm.router import ModelRouter
from shoesearch.retrieval.compose import ComposedQuery
from shoesearch.retrieval.search import SearchResult, TextToImageSearcher

#: Slots worth putting in front of the model, in the order a person would say
#: them. Deliberately the fully-populated ones plus material and closure:
#: ``heel_height`` is missing for 40% of the catalogue, and a prompt that asks
#: about an absent attribute invites the model to invent one.
DESCRIBED_SLOTS = ("gender", "sub_category", "category", "material", "closure", "toe_style")

#: The replacement instruction is the whole prompt. The first version said
#: "the one above with that change made, and everything else kept", and the
#: model read that as *add* rather than *replace*: asked for a zipper on a
#: pull-on boot it wrote "pull-on closure with a zipper", and asked for lace-up
#: on a pull-on it wrote "lace-up closure, pull-on style". The contradiction
#: goes straight into the embedding, and the metric that catches it is
#: ``old@10`` -- whether the results still carry the value the shopper asked to
#: move *away* from. S2 scored 0.448 there against S1's 0.408: worse at
#: leaving the old value behind, while winning overall on the full constraint
#: set. Found by reading the rewrites, not the aggregates.
REWRITE_PROMPT = """A shopper is looking at this shoe:
{attributes}

They said: "{feedback}"

Describe the shoe they want now.

Apply their change by **replacing** the old value, not by adding to it. If
they ask for a zipper and this shoe is pull-on, the shoe they want has a
zipper and is **not** pull-on -- do not mention pull-on at all. Keep every
attribute they did not mention.

Write a plain description of the new shoe, not an instruction.
Do not use the words "but" or "instead", and do not mention the old shoe.
One short line, no more than about 20 words. Do not invent details.

Reply with only the description.
"""


def describe(attributes: dict) -> str:
    """The base item as a few lines the model can read.

    Empty slots are dropped rather than printed as blanks: an attribute shown
    as absent is still an attribute mentioned, and the catalogue's missing
    values are missing at a rate (40% for heel height) that would put a blank
    in front of the model constantly.
    """
    lines = []
    for slot in DESCRIBED_SLOTS:
        value = attributes.get(slot)
        if not value:
            continue
        text = ", ".join(value) if isinstance(value, list | tuple) else str(value)
        if text.strip():
            lines.append(f"- {slot.replace('_', ' ')}: {text}")
    return "\n".join(lines) or "- no attributes recorded"


class RewriteSearcher:
    """S2 over a text-to-image searcher, with the rewrite behind the router.

    ``details`` has the same shape as ``SearchTools.get_item_details`` so the
    production path can pass that method straight in, and the evaluation can
    pass an adapter over its own ground truth. Nothing here reads the database
    directly, which is what keeps the retrieval layer free of the catalogue.
    """

    strategy = "s2_rewrite"

    def __init__(
        self,
        searcher: TextToImageSearcher,
        router: ModelRouter,
        details: Callable[[Sequence[str]], dict[str, dict]],
        role: str = "retrieval",
    ) -> None:
        self.searcher = searcher
        self.router = router
        self.details = details
        self.role = role
        #: A rewrite the model declined to produce. Counted rather than hidden,
        #: because falling back to the raw feedback silently would make S2 look
        #: like a weak S1 instead of a broken S2.
        self.fallbacks = 0
        #: What the model last wrote. Kept so a caller can trace or log the
        #: actual query without re-running the model call.
        self.last_rewrite = ""

    @property
    def is_warm(self) -> bool:
        return self.searcher.is_warm

    def warm(self) -> float:
        return self.searcher.warm()

    def rewrite(self, base_item_id: str, feedback: str) -> str:
        """One model call: base attributes plus feedback, out comes a description.

        On an empty reply this falls back to the feedback alone, which is the
        text-only degenerate case the alpha sweep already scores -- so a broken
        S2 degrades to a known baseline rather than to nothing, and the
        ``fallbacks`` count says how often that happened.
        """
        attributes = self.details([base_item_id]).get(base_item_id, {})
        response = self.router.complete(
            REWRITE_PROMPT.format(attributes=describe(attributes), feedback=feedback),
            role=self.role,
            purpose="s2_rewrite",
        )
        text = " ".join(response.text.split()).strip().strip('"')
        if not text:
            self.fallbacks += 1
            return feedback
        return text

    def search(
        self,
        query: ComposedQuery,
        top_k: int = 10,
        exclude: Sequence[str] = (),
        include_base: bool = False,
    ) -> SearchResult:
        """Rewrite, then search text to image.

        The base item is excluded by default, exactly as ``ComposedSearcher``
        does it. Without that, a rewrite that simply restated the base item's
        attributes and dropped the feedback would return the base item at rank
        1 and score as a success -- the failure this whole query set is built
        to expose.
        """
        description = self.rewrite(query.base_item_id, query.feedback)
        excluded = list(exclude)
        if not include_base:
            excluded.append(query.base_item_id)
        result = self.searcher.search(description, top_k=top_k, exclude=excluded)
        #: Re-labelled so a trace and a harness turn say S2 rather than
        #: "text_to_image". The strategy is the thing being compared, so a
        #: result that cannot name itself is useless in the analysis.
        self.last_rewrite = description
        return SearchResult(hits=result.hits, model=result.model, strategy=self.strategy)

    def search_many(
        self,
        queries: Sequence[ComposedQuery],
        top_k: int = 10,
        include_base: bool = False,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> list[SearchResult]:
        """Batch form for the evaluation. One model call per query regardless.

        Progress is reported because this is the first retrieval path whose
        cost is a model call per query: 400 pairs is ten minutes, and a sweep
        that prints nothing for ten minutes is indistinguishable from a hang
        (the mistake that cost an hour on the V3 pilot).
        """
        out: list[SearchResult] = []
        started = time.perf_counter()
        for i, query in enumerate(queries, start=1):
            out.append(self.search(query, top_k=top_k, include_base=include_base))
            if on_progress is not None:
                on_progress(i, len(queries))
            elif i % 25 == 0 or i == len(queries):
                elapsed = time.perf_counter() - started
                left = (elapsed / i) * (len(queries) - i)
                print(
                    f"      {i}/{len(queries)} rewritten"
                    f"   {elapsed / 60:.1f}m elapsed, ~{left / 60:.1f}m left",
                    flush=True,
                )
        return out
