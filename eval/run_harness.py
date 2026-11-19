"""Run the evaluation harness over V0 and V1.

M1 ships the skeleton: real targets, a scripted shopper, success@k, turns, and
a run store. The LLM shopper (D8) and the multi-agent variants arrive in M2
and M3 behind the same interfaces.

Read the numbers it prints as a **floor**, not as evidence about agents. The
scripted shopper names catalogue attributes plainly, which is the one thing a
conventional pipeline is good at; V1 here runs on a deliberately literal fake
LLM. Both caveats are printed with the results so they cannot be quoted loose.

Usage::

    uv run python eval/run_harness.py
    uv run python eval/run_harness.py --targets 60 --seeds 3 --split held_out
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT), str(_ROOT / "src")]

from eval.harness import MAX_TURNS, SessionResult, run_session  # noqa: E402
from eval.query_sets import load_attributes  # noqa: E402
from eval.run_store import aggregate_by_band, print_aggregates, save_run  # noqa: E402
from eval.shopper import ScriptedShopper  # noqa: E402
from eval.targets import (  # noqa: E402
    Target,
    describe_bands,
    load_targets,
    sample_targets,
    save_targets,
    split_dev_held_out,
)
from shoesearch.agents.tools import CatalogueTools  # noqa: E402
from shoesearch.agents.v0_pipeline import V0Pipeline, Vocabulary  # noqa: E402
from shoesearch.agents.v1_agent import V1Agent  # noqa: E402
from shoesearch.config import load_config  # noqa: E402
from shoesearch.demo import fake_handler  # noqa: E402
from shoesearch.llm.router import ModelRouter  # noqa: E402
from shoesearch.tracing import Tracer  # noqa: E402

TARGETS_PATH = _ROOT / "eval" / "targets.json"


def build_architecture(name: str, tools, vocabulary, config, tracer=None):  # noqa: ANN001, ANN201
    """A fresh instance per session: carried state would leak between targets."""
    if name == "V0":
        return V0Pipeline(tools, vocabulary, top_k=config.retrieval.top_k)
    if name == "V1":
        router = ModelRouter.with_fake(handler=fake_handler, tracer=tracer)
        return V1Agent(tools, router, config.retrieval.top_k)
    raise ValueError(f"unknown architecture {name!r}")


async def run_all(
    names: list[str],
    targets: list[Target],
    tools,  # noqa: ANN001
    vocabulary: Vocabulary,
    config,  # noqa: ANN001
    attributes: dict,
    seeds: int,
    traces: list[Tracer] | None = None,
) -> dict[str, list[SessionResult]]:
    sessions: dict[str, list[SessionResult]] = {name: [] for name in names}
    total = len(names) * len(targets) * seeds
    done = 0

    for name in names:
        for target in targets:
            for seed_offset in range(seeds):
                seed = config.seed + seed_offset
                # One tracer per session, shared by the router, the tools and
                # the turn loop so the spans form one tree (D10).
                tracer = Tracer()
                tools.tracer = tracer
                architecture = build_architecture(name, tools, vocabulary, config, tracer)
                shopper = ScriptedShopper(target=target, seed=seed)
                sessions[name].append(
                    await run_session(
                        architecture,
                        shopper,
                        attributes,
                        target_band=target.band,
                        seed=seed,
                        tracer=tracer,
                    )
                )
                if traces is not None:
                    traces.append(tracer)
                done += 1
                if done % 25 == 0 or done == total:
                    print(f"    {done}/{total} sessions", flush=True)
    return sessions


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    parser = argparse.ArgumentParser(description="Run the evaluation harness")
    parser.add_argument("--targets", type=int, default=60, help="targets to sample")
    parser.add_argument("--seeds", type=int, default=1, help="runs per (target, architecture)")
    parser.add_argument("--split", default="dev", choices=("dev", "held_out", "all"))
    parser.add_argument("--variants", default="V0,V1", help="comma-separated")
    parser.add_argument("--model", default="fashion")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resample", action="store_true", help="ignore a cached targets.json")
    args = parser.parse_args(argv)

    spec = config.embedding.models[args.model]
    if not config.paths.db_path.exists():
        print(f"no catalogue at {config.paths.db_path}. Run the ingest first.")
        return 2

    attributes = load_attributes(config)
    tools = CatalogueTools.for_model(config, spec)

    # Warm before the first session, not inside it. Otherwise session one
    # carries the whole encoder load and its first-turn latency is ~5 s of
    # model loading, which would poison the p50 and p95 this run reports.
    print(f"warming the text encoder: {tools.warm() * 1000:.0f} ms (outside every session)")

    if TARGETS_PATH.exists() and not args.resample:
        targets = load_targets(TARGETS_PATH)
        print(f"targets: {len(targets)} from {TARGETS_PATH.name}")
    else:
        print(f"sampling {args.targets} targets by near-duplicate density...")
        targets = sample_targets(tools.index, attributes, count=args.targets, seed=config.seed)
        save_targets(targets, TARGETS_PATH)
        print(f"targets: {len(targets)} written to {TARGETS_PATH.name}")
    print(describe_bands(targets))

    dev, held_out = split_dev_held_out(targets, seed=config.seed)
    chosen = {"dev": dev, "held_out": held_out, "all": targets}[args.split]
    print(f"\nsplit: {args.split} ({len(chosen)} targets), {args.seeds} seed(s) each")

    vocabulary = Vocabulary.from_catalogue(config)
    names = [n.strip() for n in args.variants.split(",") if n.strip()]

    traces: list[Tracer] = []
    sessions = asyncio.run(
        run_all(names, chosen, tools, vocabulary, config, attributes, args.seeds, traces)
    )

    print("\n--- results (scripted shopper: a floor, not evidence about agents) ---")
    all_rows = []
    for name in names:
        rows = aggregate_by_band(sessions[name], seed=config.seed)
        all_rows.extend(rows)
        print_aggregates(rows)

    print(
        "\n  Caveats, which travel with these numbers:"
        "\n    - the shopper names catalogue attributes plainly, which is exactly"
        "\n      what a slot-filling pipeline is good at, so V0 is flattered here"
        "\n    - V1 runs on a literal fake LLM (D13: no LangGraph, no Ollama in M1)"
        "\n    - success means the target entered the top k at any turn, max"
        f" {MAX_TURNS} turns"
    )

    # Latency attribution (D10). Overhead is the turn time that was neither a
    # model call nor a tool call, i.e. what orchestration itself cost.
    print("\n--- where the time went (per session, median) ---")
    for name in names:
        rollups = [
            t.rollup()
            for t in traces
            if t.spans and t.spans[0].attributes.get("session.architecture") == name
        ]
        if not rollups:
            continue

        def median(key: str, rows: list[dict] = rollups) -> float:
            return statistics.median(row[key] for row in rows)

        print(
            f"  {name}: wall {median('wall_time_s') * 1000:.1f} ms"
            f"   model {median('model_time_s') * 1000:.1f} ms"
            f"   tools {median('tool_time_s') * 1000:.1f} ms"
            f"   overhead {median('overhead_s') * 1000:.1f} ms"
            f"   ({median('spans'):.0f} spans)"
        )
    if traces:
        trace_path = _ROOT / "eval" / "runs" / f"traces-{args.split}.jsonl"
        trace_path.unlink(missing_ok=True)
        for tracer in traces:
            tracer.to_jsonl(trace_path)
        print(f"  {sum(len(t.spans) for t in traces)} spans written to {trace_path.name}")
        print("\n  one example trace:")
        print("\n".join("    " + line for line in traces[-1].tree().split("\n")))

    out = args.out or (_ROOT / "eval" / "runs" / f"harness-{args.split}.json")
    save_run(
        out,
        [s for name in names for s in sessions[name]],
        config={
            "seed": config.seed,
            "model": spec.label,
            "backend": config.retrieval.backend,
            "top_k": config.retrieval.top_k,
            "max_turns": MAX_TURNS,
            "split": args.split,
            "seeds_per_target": args.seeds,
            "shopper": "scripted",
            "variants": names,
        },
        aggregates=all_rows,
    )
    print(f"\n  written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
