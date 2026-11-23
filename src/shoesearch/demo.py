"""Run the M1 pieces against the real catalogue, by hand.

The tests exercise everything against synthetic fixtures, which is right for
tests but means nothing ever prints a real shoe. This does: it wires the real
index and SQLite store into V0, V1 and S1 and runs a scripted conversation,
so the output can be read and judged rather than merely asserted on.

It is a inspection tool, not part of the evaluation. Numbers come from
``eval/recall_benchmark.py`` and ``eval/alpha_sweep.py``.

Requires the catalogue ingested and at least one index built::

    uv run python -m shoesearch.demo
    uv run python -m shoesearch.demo --variant v0 --model baseline
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys

from shoesearch.agents.interface import Done, SessionState, ShowResults, Speak, Utterance
from shoesearch.agents.tools import CatalogueTools, SearchTools
from shoesearch.agents.v0_pipeline import V0Pipeline, Vocabulary
from shoesearch.agents.v1_agent import V1Agent
from shoesearch.config import Config, load_config
from shoesearch.llm.router import ModelRouter
from shoesearch.retrieval.compose import ComposedQuery, ComposedSearcher
from shoesearch.retrieval.search import ImageIndex
from shoesearch.tracing import Tracer

#: A short conversation that exercises a search, a refinement and an accept.
SCRIPT = (
    "I'm looking for black leather ankle boots for women",
    "something with a zipper",
    "that's perfect, thanks",
)


def describe(details: dict) -> str:
    """One readable line for a catalogue row."""
    parts = [
        details.get("brand") or "?",
        details.get("sub_category") or details.get("category") or "?",
    ]
    for field_name in ("material", "closure", "gender"):
        value = details.get(field_name)
        if value:
            parts.append(str(value))
    return " | ".join(parts)


def show(tools: SearchTools, item_ids: list[str], limit: int = 5) -> None:
    details = tools.get_item_details(item_ids[:limit])
    for position, item_id in enumerate(item_ids[:limit], start=1):
        row = details.get(item_id, {})
        print(f"      {position}. {item_id:<22} {describe(row)}")


def fake_handler(prompt: str) -> str:
    """Stand in for the LLM V1 will use in M2 (D13 spike, no LangGraph in M1).

    Deliberately literal: it echoes the utterance back as a search query. That
    is roughly the weakest useful agent, which is the right floor for M1 --
    anything a real model adds should show up as a difference against this.
    """
    if "Reply with only JSON" in prompt:
        match = re.search(r"Shopper just said: (.+)", prompt)
        utterance = match.group(1).strip() if match else "shoes"
        return f'{{"tool": "search_text", "query": {utterance!r}}}'.replace("'", '"')
    return "Here are a few that match. Tell me what to change."


async def run_conversation(architecture, tools: SearchTools, label: str) -> None:
    print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
    session = SessionState(session_id=f"demo-{architecture.name.lower()}")

    for text in SCRIPT:
        print(f"\n  shopper: {text!r}")
        async for event in architecture.respond(session, Utterance(text=text)):
            if isinstance(event, Speak):
                print(f"    says:  {event.text}")
            elif isinstance(event, ShowResults):
                print(f"    shows: {len(event.hits)} results  (strategy: {event.strategy})")
                show(tools, [hit.item_id for hit in event.hits])
            elif isinstance(event, Done):
                print(f"    done:  {event.reason}")


def run_s1(config: Config, spec, tools: CatalogueTools) -> None:
    """S1 composition on a real shoe: find one, then ask to change it."""
    rule = "=" * 70
    print(f"\n{rule}\nS1 embedding composition (alpha={config.retrieval.compose_alpha})\n{rule}")

    seed_query = "black leather ankle boots for women"
    base_hit = tools.search_text(seed_query, top_k=1).hits[0]
    base_id = base_hit.item_id
    print(f"\n  base shoe, from {seed_query!r}:")
    show(tools, [base_id])

    index: ImageIndex = tools.index
    searcher = ComposedSearcher(index, spec, config)

    for feedback in ("but in suede", "but with a lace up", "but in red"):
        result = searcher.search(ComposedQuery(base_item_id=base_id, feedback=feedback), top_k=5)
        print(f"\n  {feedback!r} ->")
        show(tools, result.item_ids)

    print("\n  image-to-image for comparison (the feedback ignored entirely):")
    show(tools, index.search_similar(base_id, top_k=5).item_ids)


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    parser = argparse.ArgumentParser(description="Run V0, V1 and S1 on the real catalogue")
    parser.add_argument("--variant", default="all", choices=("all", "v0", "v1", "s1"))
    parser.add_argument("--model", default="fashion", help="a key from [embedding.models]")
    parser.add_argument("--trace", action="store_true", help="print the span tree (D10)")
    parser.add_argument(
        "--agent-backend",
        default="fake",
        choices=("fake", "ollama"),
        help="what V1 thinks with. The default stand-in needs no Ollama and keeps this "
        "runnable anywhere; 'ollama' is the real model (D26) and is what the UI runs",
    )
    parser.add_argument(
        "--otel", action="store_true", help="also export the trace to the OTel console exporter"
    )
    parser.add_argument(
        "--no-warm",
        action="store_true",
        help="skip warming the text encoder, so the cold start lands in the first turn instead "
        "(use with --trace to show the difference the warm-up makes)",
    )
    args = parser.parse_args(argv)

    if args.model not in config.embedding.models:
        print(f"unknown model {args.model!r}; have {sorted(config.embedding.models)}")
        return 2
    spec = config.embedding.models[args.model]

    if not config.paths.db_path.exists():
        print(f"no catalogue at {config.paths.db_path}. Run the ingest first.")
        return 2
    index_dir = config.paths.index_dir / spec.label
    if not index_dir.exists():
        print(f"no index at {index_dir}. Run the embedding job first.")
        return 2

    print(f"catalogue: {config.paths.db_path}")
    print(f"index:     {index_dir}  (backend: {config.retrieval.backend})")

    tracer = Tracer() if (args.trace or args.otel) else None
    tools = CatalogueTools.for_model(config, spec, tracer=tracer)

    # Warm before any turn runs, or the encoder load lands inside the first
    # search and distorts every first-turn number. --no-warm keeps the old
    # behaviour available so the two traces can be compared.
    if args.no_warm:
        print("encoder:   NOT warmed (--no-warm); the first search will pay the load")
    else:
        print(f"encoder:   warmed in {tools.warm() * 1000:.0f} ms (before any turn)")

    if args.variant in ("all", "v0"):
        vocabulary = Vocabulary.from_catalogue(config)
        print(
            f"\nV0 vocabulary: {len(vocabulary.sub_categories)} sub-categories,"
            f" {len(vocabulary.materials)} materials, {len(vocabulary.closures)} closures,"
            f" {len(vocabulary.brands)} brands"
        )
        asyncio.run(
            run_conversation(
                V0Pipeline(tools, vocabulary, top_k=config.retrieval.top_k),
                tools,
                "V0: conventional pipeline (rules and templates, no LLM)",
            )
        )

    if args.variant in ("all", "v1"):
        if args.agent_backend == "ollama":
            from shoesearch.llm.ollama import OllamaBackend

            router = ModelRouter(
                {"agent": OllamaBackend(config.llm.model, host=config.llm.host)},
                default="agent",
                tracer=tracer,
            )
            label = f"V1: single agent with tools ({config.llm.model})"
        else:
            router = ModelRouter.with_fake(handler=fake_handler, tracer=tracer)
            label = "V1: single agent with tools (fake LLM; --agent-backend ollama is the real one)"
        agent = V1Agent(tools, router, top_k=config.retrieval.top_k)
        asyncio.run(run_conversation(agent, tools, label))
        print(
            f"\n  router: {router.call_count} model calls,"
            f" {router.total_tokens} tokens, {agent.fallbacks} fallbacks"
        )

    if args.variant in ("all", "s1"):
        run_s1(config, spec, tools)

    if tracer is not None and tracer.spans:
        rule = "=" * 70
        print(f"\n{rule}\nTrace: {len(tracer.spans)} spans\n{rule}")
        print(tracer.tree())
        rollup = tracer.rollup()
        print(
            f"\n  wall {rollup['wall_time_s'] * 1000:.1f} ms"
            f"   model {rollup['model_time_s'] * 1000:.1f} ms"
            f"   tools {rollup['tool_time_s'] * 1000:.1f} ms"
            f"   overhead {rollup['overhead_s'] * 1000:.1f} ms"
        )
        # Reported beside the rest rather than folded into it: the warm-up
        # cost is real and someone should see it, but it is startup and not
        # part of any turn, so adding it to overhead would misattribute a
        # model load as orchestration.
        if rollup["startup_s"]:
            print(f"  startup (warm-ups, outside every turn) {rollup['startup_s'] * 1000:.1f} ms")
        if args.otel:
            from shoesearch.tracing import console_exporter, export_to_otel

            print(f"\n  exporting {len(tracer.spans)} spans to OpenTelemetry (D19):")
            export_to_otel(tracer, console_exporter()).shutdown()

    return 0


if __name__ == "__main__":
    sys.exit(main())
