"""The retrieval tools an architecture may offer, and one runner for all of them.

**Why this module exists: tool parity is a fairness requirement, not tidiness.**
V3's retrieval agent could reach S1 composition and V1 could not, so any gap
between them confounded "a team of specialists" with "a better toolbox". The
tool set is not a property of an architecture -- nothing stops a single agent
having four tools -- so comparing a four-tool team against a two-tool agent
measures the toolbox. Adding S2 to V3 alone would have made that worse.

So V1, V2 and V3 all take their menu from here, and the re-validation gives
them the same one (D42). The two-tool agent stays reachable as
``V1-no-refinement``, because every V1 number on the record was measured on it.

**The menu says what each tool does and not what it costs.** S2 is roughly
485x S1's latency (D41), and telling the model that would push it away from S2
for reasons that are the harness's business rather than the agent's. Cost is
measured, not hinted; if an architecture should trade accuracy for latency,
that belongs in an explicit mechanism, not in an adjective.
"""

from __future__ import annotations

from collections.abc import Sequence

from shoesearch.agents.interface import SessionState

#: name -> the line the model sees. Order is the order they are offered in.
TOOL_MENU: dict[str, str] = {
    "search_text": (
        "search_text(query: str)                      "
        "- find shoes matching a description"
    ),
    "search_similar": (
        "search_similar(item_id: str)                 "
        "- shoes that look like one already shown"
    ),
    "search_composed": (
        "search_composed(item_id: str, feedback: str) "
        "- take one shown shoe and change it"
    ),
    "search_rewritten": (
        "search_rewritten(item_id: str, feedback: str) "
        "- describe one shown shoe changed, then search for that"
    ),
    "search_relevance": (
        "search_relevance(item_id: str, feedback: str) "
        "- change one shown shoe, using the whole page to judge what fits"
    ),
}

#: What V1 and V2 were measured with through M2: no way to refine a shown shoe.
SEARCH_ONLY: tuple[str, ...] = ("search_text", "search_similar")

#: The full menu, which the re-validation gives every architecture.
ALL_TOOLS: tuple[str, ...] = tuple(TOOL_MENU)

#: The three that act on a shown shoe rather than starting afresh.
REFINEMENT_TOOLS: tuple[str, ...] = ("search_composed", "search_rewritten", "search_relevance")

#: What the single-agent variants ship with.
#:
#: The re-validation offered them all four and they declined: V1 picked
#: ``search_composed`` on 4 of 427 turns and scored *worse* than the two-tool
#: agent (0.900 against 0.967 satisfied@5, 0-4 paired). The full menu stays
#: reachable as ``V1-full`` and ``V2-full`` because the comparison needs
#: parity; parity is a property of the experiment, not of the product.
DEFAULT_TOOLS: tuple[str, ...] = SEARCH_ONLY


def variant_name(prefix: str, names: Sequence[str]) -> str:
    """``V1`` for the shipped menu, ``V1-full`` for all five, else explicit.

    The name is derived rather than passed so that a run file can never
    record a variant under a name whose tool set it did not have.
    """
    held = set(names)
    if held == set(DEFAULT_TOOLS):
        return prefix
    if held == set(ALL_TOOLS):
        return f"{prefix}-full"
    kept = [n for n in TOOL_MENU if n in held]
    return f"{prefix}-" + "+".join(n.removeprefix("search_") for n in kept)


#: The order the probe found moves `search_relevance` from 20.0% to 66.7% of
#: refinement picks with **no words changed** (D49). Kept beside the canonical
#: order rather than replacing it, because nothing yet shows the better
#: distribution *scores* better, and a session run is what decides that.
RELEVANCE_FIRST: tuple[str, ...] = (
    "search_text",
    "search_similar",
    "search_relevance",
    "search_composed",
    "search_rewritten",
)

#: Menu orderings a run can select. "shipped" is the canonical order and is the
#: default, so nothing changes unless a run asks for it.
MENU_ORDERS: dict[str, tuple[str, ...] | None] = {
    "shipped": None,
    "relevance-first": RELEVANCE_FIRST,
}


def menu_text(names: Sequence[str], order: Sequence[str] | None = None) -> str:
    """The tool list for a prompt.

    Without ``order`` this renders in canonical menu order whatever order was
    passed, which is the shipped behaviour and the thing arm B of the probe
    exists to defeat: the live builder used to re-sort unconditionally, so the
    ordering effect D49 measured could not be reproduced in a session at all.

    With ``order``, tools are listed in that order and any offered tool the
    ordering omits is appended in canonical order, so a menu can never silently
    lose a tool it was given. That matters for D42: a reordering must not become
    a tool-set difference, or it stops being a test of presentation.
    """
    unknown = set(names) - set(TOOL_MENU)
    if unknown:
        raise ValueError(f"unknown tools {sorted(unknown)}")
    held = set(names)
    if order is None:
        sequence = [name for name in TOOL_MENU if name in held]
    else:
        unknown_order = set(order) - set(TOOL_MENU)
        if unknown_order:
            raise ValueError(f"unknown tools in order {sorted(unknown_order)}")
        first = [name for name in order if name in held]
        rest = [name for name in TOOL_MENU if name in held and name not in set(first)]
        sequence = first + rest
    return "\n".join(f"  {TOOL_MENU[name]}" for name in sequence)


def base_item(asked_for: object, session: SessionState, exclude: Sequence[str] = ()) -> str | None:
    """The shown shoe to refine: what the model named, else the top hit.

    "That one" almost always means the one at the top, and the ablation
    measured this heuristic as being as good as a model call for the job
    (D38). Anything in ``exclude`` is skipped, because refining a shoe that
    has already been rejected inherits the error the rejection was about --
    the defect that cost V3 the hard band (D37).
    """
    off_limits = set(exclude)
    if asked_for and str(asked_for) not in off_limits:
        return str(asked_for)
    return next((item for item in session.shown if item not in off_limits), None)


def run_tool(
    tools,  # noqa: ANN001 - a SearchTools
    tool: str,
    arguments: dict,
    session: SessionState,
    utterance: str,
    top_k: int = 10,
    exclude: Sequence[str] = (),
):  # noqa: ANN201 - a SearchResult
    """Run one tool call, raising ValueError on anything unusable.

    Callers treat the raise as a tool-call error and fall back to a text
    search, which is a failure mode the study reports rather than a crash.
    """
    if tool == "search_text":
        query = arguments.get("query") or arguments.get("text") or ""
        if not str(query).strip():
            raise ValueError("search_text needs a query")
        return tools.search_text(str(query), top_k=top_k, exclude=exclude)

    if tool == "search_similar":
        item_id = base_item(arguments.get("item_id"), session, exclude)
        if not item_id:
            raise ValueError("search_similar needs an item_id")
        return tools.search_similar(str(item_id), top_k=top_k)

    if tool in REFINEMENT_TOOLS:
        item_id = base_item(arguments.get("item_id"), session, exclude)
        if not item_id:
            raise ValueError(f"{tool} has no shown shoe left to build on")
        feedback = arguments.get("feedback") or arguments.get("query") or utterance
        if not str(feedback).strip():
            raise ValueError(f"{tool} needs feedback")
        if tool == "search_relevance":
            # S3 judges the page, so it needs the page. Last turn's results
            # are what the shopper is reacting to; ``shown`` accumulates
            # every result of the session and would drag in shoes they have
            # long since moved past.
            page = [hit.item_id for hit in session.last_results] or list(session.shown[:top_k])
            return tools.search_relevance(
                str(item_id), str(feedback), page, top_k=top_k, exclude=exclude
            )
        runner = tools.search_composed if tool == "search_composed" else tools.search_rewritten
        return runner(str(item_id), str(feedback), top_k=top_k, exclude=exclude)

    raise ValueError(f"unknown tool {tool!r}")
