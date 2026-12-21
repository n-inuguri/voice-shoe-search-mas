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
import json
import os
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT), str(_ROOT / "src")]

from eval.harness import MAX_TURNS, SessionResult, run_session, session_from_dict  # noqa: E402
from eval.query_sets import load_attributes  # noqa: E402
from eval.run_store import aggregate_by_band, print_aggregates, save_run  # noqa: E402
from eval.shopper import LLMShopper, ScriptedShopper, Shopper  # noqa: E402
from eval.targets import (  # noqa: E402
    Target,
    describe_bands,
    load_targets,
    sample_targets,
    save_targets,
    split_dev_held_out,
)
from shoesearch.agents.toolmenu import ALL_TOOLS, MENU_ORDERS  # noqa: E402
from shoesearch.agents.tools import CatalogueTools  # noqa: E402
from shoesearch.agents.v0_pipeline import V0Pipeline, Vocabulary  # noqa: E402
from shoesearch.agents.v1_agent import V1Agent  # noqa: E402
from shoesearch.agents.v2_talker_reasoner import V2TalkerReasoner  # noqa: E402
from shoesearch.agents.v3_specialist_team import ROLES as V3_ROLES  # noqa: E402
from shoesearch.agents.v3_specialist_team import V3SpecialistTeam  # noqa: E402
from shoesearch.agents.v4_router import V4Router  # noqa: E402
from shoesearch.config import load_config  # noqa: E402
from shoesearch.demo import fake_handler  # noqa: E402
from shoesearch.llm.openrouter import API_KEY_ENV  # noqa: E402
from shoesearch.llm.router import FakeLLM, ModelRouter  # noqa: E402
from shoesearch.llm.spend import SpendMeter  # noqa: E402
from shoesearch.tracing import Tracer  # noqa: E402

TARGETS_PATH = _ROOT / "eval" / "targets.json"

#: ``--talker-model local`` keeps V2's and V3's talker on the local Ollama
#: model while the reasoner is hosted, so a scaling arm moves exactly one
#: variable. The literal is a sentinel rather than a model id; no OpenRouter
#: model is named "local", and `make_backends` is the only place it is read.
LOCAL_TALKER = "local"


@dataclass(frozen=True)
class HostedArm:
    """One hosted model pairing, for the reference run.

    The **talker stays small** even on a hosted arm. V2's design is a small
    fast model speaking while a capable one retrieves, so scaling the talker up
    with the reasoner would change the architecture under test rather than the
    capability under test. The pairing is recorded in the run file either way.

    ``talker_model`` may be :data:`LOCAL_TALKER`, which keeps the talker on the
    local Ollama model while the thinker is hosted. **That is what a scaling
    arm wants**, and it is the default here: the question is what a larger
    *reasoner* does, so the reasoner is the only thing that may change. Hosting
    the talker too would move two variables at once and, for the frontier arm,
    would put a $10/M model in the role whose entire premise is that it is
    cheap and fast, deleting the latency advantage the arm exists to measure.
    """

    model: str
    talker_model: str
    providers: tuple[str, ...] = ()
    temperature: float | None = 0.0
    reasoning: dict | None = None
    max_tokens: int | None = None

    def as_dict(self) -> dict:
        return {
            "model": self.model,
            "talker_model": self.talker_model,
            "providers": list(self.providers),
            "temperature": self.temperature,
            "reasoning": self.reasoning,
            "max_tokens": self.max_tokens,
        }


def trace_path_for(out: Path) -> Path:
    """Where a run's spans go: beside its run file and named after it.

    Keyed by split alone, as it was until 2026-11-30, every run on a split
    deleted the previous one's spans without saying so. The held-out batch ran
    one variant per invocation, so five variants' traces were destroyed in turn
    and the hosted arm then overwrote the survivor. No published number came
    from the trace file, which is the only reason this cost nothing.
    """
    return out.parent / f"traces-{out.stem}.jsonl"


def flush_spans(traces: list[Tracer], path: Path, flushed: int) -> int:
    """Append the spans of every trace finished since ``flushed``.

    Spans used to be written once, after the last session, which meant a run
    that died wrote none at all: the three ladder rungs that failed on
    2026-12-01 kept their sessions, through the partial run file, but not one
    of the calls that produced them. Appending as sessions finish keeps the
    per-call record of work already paid for, and returns the new high-water
    mark so the next flush writes only what is new.
    """
    for tracer in traces[flushed:]:
        tracer.to_jsonl(path)
    return len(traces)


def partial_path_for(out: Path) -> Path:
    """Where the in-flight sessions are kept while a run is still going.

    A hosted arm is ~100 minutes and the provider can refuse a call at any
    point in it. Until 2026-12-01 the run file was written once, after the
    last session, so any failure threw away the whole arm and its spend. This
    sidecar is rewritten every five sessions and deleted on a clean finish,
    so what is left on disk is always either a finished run or the wreckage
    of one that did not finish, never nothing.
    """
    return out.parent / f"{out.stem}.partial.json"


def describe_thinker(args, config, hosted=None) -> str:  # noqa: ANN001
    """One line naming what the agents actually ran on.

    This printed **"the fake LLM"** for any backend that was not ``ollama``,
    so the first hosted smoke run announced a fake model while billing a real
    one, and it printed nothing at all for a V3-only run because it was gated
    on ``"V1" in args.variants``. The run file was right throughout; only the
    line a person reads while the run is in flight was wrong.

    That is the D59 and D60 shape for the third time: the system does the right
    thing and the reporting says otherwise. It matters more here than there,
    because this line is the operator's evidence about where the money went.
    """
    if args.agent_backend == "openrouter":
        if hosted is None:
            return "openrouter, but no arm was built (this is a bug)"
        talker = (
            f"local {config.llm.talker_model}"
            if hosted.talker_model == LOCAL_TALKER
            else hosted.talker_model
        )
        return f"{hosted.model} via OpenRouter, talker {talker}"
    if args.agent_backend == "ollama":
        return f"{config.llm.model} via Ollama (D26), talker {config.llm.talker_model}"
    return "the fake LLM (echoes the utterance back as a query)"


def make_backends(backend: str, config, hosted: HostedArm | None = None):  # noqa: ANN001, ANN201
    """``(thinker, talker)`` for a backend name, built once so three call sites
    cannot drift apart.

    V1 uses only the thinker; V2 and V3 use both. The fake backend returns the
    *same* instance twice on purpose, which exercises the wiring and measures
    nothing about the split.
    """
    if backend == "ollama":
        from shoesearch.llm.ollama import OllamaBackend

        return (
            OllamaBackend(config.llm.model, host=config.llm.host),
            OllamaBackend(config.llm.talker_model, host=config.llm.host),
        )
    if backend == "openrouter":
        from shoesearch.llm.openrouter import OpenRouterBackend

        if hosted is None:
            raise ValueError("the openrouter backend needs a HostedArm")
        options = {"temperature": hosted.temperature}
        thinker = OpenRouterBackend(
            hosted.model,
            providers=hosted.providers,
            options=options,
            reasoning=hosted.reasoning,
            max_tokens=hosted.max_tokens,
        )
        if hosted.talker_model == LOCAL_TALKER:
            # Mixed on purpose: hosted reasoner, local talker. See HostedArm.
            from shoesearch.llm.ollama import OllamaBackend

            return thinker, OllamaBackend(config.llm.talker_model, host=config.llm.host)
        return (
            thinker,
            OpenRouterBackend(
                hosted.talker_model,
                providers=hosted.providers,
                options=options,
                reasoning=hosted.reasoning,
                max_tokens=hosted.max_tokens,
            ),
        )
    shared = FakeLLM(handler=fake_handler)
    return shared, shared


def build_architecture(  # noqa: ANN201
    name: str, tools, vocabulary, config, tracer=None, backend="fake", menu_order=None,  # noqa: ANN001
    hosted=None, meter=None,  # noqa: ANN001
):
    """A fresh instance per session: carried state would leak between targets.

    ``backend`` chooses what V1 thinks with. ``fake`` is the M1 stand-in that
    echoes the utterance back as a query -- free, deterministic, and roughly
    the weakest useful agent, which is the right floor for a regression check.
    ``ollama`` is the real thing (D26). A V1-versus-V0 number means nothing
    until this is ``ollama`` *and* the shopper is an LLM: with either half
    faked, the comparison measures the stand-in. ``openrouter`` is the hosted
    reference run, which asks whether the architecture results are about
    architecture or about an 8B model; ``meter`` carries its spend ceiling.
    """
    def roles_for(variant: str):  # noqa: ANN001, ANN202
        """``V1-full`` and ``V2-full`` are the four-tool agents the
        re-validation ran, kept reachable because any comparison against V3
        needs tool parity (D42). The plain names are the shipped two-tool
        agents (D43), which is also what every V1 and V2 number through M2
        was measured on. ``None`` means "the agent's own default".

        **The ``-full`` suffix means two different things**, and only one of
        them is this one. ``V3-full`` is the five-role team (D38), not a tool
        menu, and it never reaches this function: V3 is built below without
        calling it, and its own default is already ``ALL_TOOLS``. So the
        suffix test is correct today by a route it does not state. Anything
        that starts routing V3 through here would hand ``V3-full`` the tool
        menu it already has and silently change what the name means."""
        return ALL_TOOLS if variant.endswith("-full") else None

    if name == "V0":
        return V0Pipeline(tools, vocabulary, top_k=config.retrieval.top_k)
    if name == "V4":
        # The branches are built through this same function, so V4 routes
        # between exactly the V0 and V1 every other row of the table was
        # measured on -- not near-copies of them (D51).
        return V4Router(
            cheap=build_architecture(
                "V0", tools, vocabulary, config, tracer, backend, menu_order, hosted, meter
            ),
            capable=build_architecture(
                "V1", tools, vocabulary, config, tracer, backend, menu_order, hosted, meter
            ),
            vocabulary=vocabulary,
            tracer=tracer,
        )
    if name in ("V1", "V1-full"):
        thinker, _ = make_backends(backend, config, hosted)
        router = ModelRouter({"agent": thinker}, default="agent", tracer=tracer, meter=meter)
        # S2 bills its model call to the architecture that chose it.
        tools.attach_rewriter(router)
        return V1Agent(
            tools, router, config.retrieval.top_k,
            tool_names=roles_for(name), menu_order=menu_order,
        )
    if name in ("V2", "V2-full"):
        # Two roles, two models: a small talker and the full reasoner. With
        # the fake backend both roles share one stand-in, which exercises the
        # wiring but measures nothing about the split.
        thinker, talker = make_backends(backend, config, hosted)
        backends = {"talker": talker, "reasoner": thinker}
        router = ModelRouter(backends, default="reasoner", tracer=tracer, meter=meter)
        tools.attach_rewriter(router, role="reasoner")
        return V2TalkerReasoner(
            tools, router, config.retrieval.top_k,
            tool_names=roles_for(name), menu_order=menu_order,
        )
    if name == "V3" or name == "V3-full" or name.startswith("V3-no-"):
        # ``V3-no-critic``, ``V3-no-preference`` and so on: the ablation. The
        # switched-off role still gets a backend entry, because an ablation
        # that also changed the router's shape would confound the two.
        roles = None
        if name == "V3-full":
            # The five-role team the pilot and the ablation reference were
            # measured on. Plain ``V3`` is now four roles (D38), so the
            # historical runs need a name of their own to stay reproducible.
            roles = frozenset(V3_ROLES)
        if name.startswith("V3-no-"):
            off = set(name.removeprefix("V3-no-").split("-"))
            unknown = off - set(V3_ROLES)
            if unknown:
                raise ValueError(f"unknown role(s) {sorted(unknown)} in {name!r}")
            roles = frozenset(V3_ROLES) - off
        # Five roles. Four of them share one backend rather than being tuned
        # per role: the comparison is between *topologies*, so a per-role model
        # choice would confound the team with the models it happens to use, and
        # one resident 8B model is also what fits beside the talker in 24 GB.
        thinker, talker = make_backends(backend, config, hosted)
        backends = {
            "talker": talker,
            "intent": thinker,
            "preference": thinker,
            "retrieval": thinker,
            "critic": thinker,
        }
        router = ModelRouter(backends, default="retrieval", tracer=tracer, meter=meter)
        tools.attach_rewriter(router)
        return V3SpecialistTeam(
            tools, router, config.retrieval.top_k,
            roles=roles, menu_order=menu_order,
        )
    raise ValueError(f"unknown architecture {name!r}")


def build_shopper(kind: str, target: Target, seed: int, config, model: str) -> Shopper:  # noqa: ANN001
    """A fresh shopper per session, with its own router.

    The shopper's router is deliberately **not** the architecture's. It is
    measurement apparatus: its calls, tokens and latency are reported
    separately, so evaluating V0 -- which makes no model call of its own --
    does not appear to cost model time. Its tracer is separate for the same
    reason, or the shopper's seconds would land in the architecture's
    ``model_time_s``.
    """
    if kind == "scripted":
        return ScriptedShopper(target=target, seed=seed)
    if kind == "llm":
        from shoesearch.llm.ollama import OllamaBackend

        # The seed reaches the model itself, and the temperature is non-zero,
        # so repeats of the same target genuinely differ. Greedy decoding
        # would make D8's three runs byte-identical and report a zero-width
        # interval -- false precision dressed as determinism. Reproducibility
        # is kept by the seed, not by refusing to sample.
        backend = OllamaBackend(
            model,
            host=config.llm.host,
            options={"temperature": config.llm.shopper_temperature, "seed": seed},
        )
        router = ModelRouter({"shopper": backend}, default="shopper", tracer=Tracer())
        return LLMShopper(target=target, router=router, seed=seed)
    raise ValueError(f"unknown shopper {kind!r}")


async def run_all(
    names: list[str],
    targets: list[Target],
    tools,  # noqa: ANN001
    vocabulary: Vocabulary,
    config,  # noqa: ANN001
    attributes: dict,
    seeds: int,
    traces: list[Tracer] | None = None,
    shopper_kind: str = "scripted",
    shopper_model: str = "",
    agent_backend: str = "fake",
    menu_order: Sequence[str] | None = None,
    hosted: HostedArm | None = None,
    meter: SpendMeter | None = None,
    checkpoint: Callable[[dict[str, list[SessionResult]]], None] | None = None,
    done_already: dict[str, list[SessionResult]] | None = None,
) -> dict[str, list[SessionResult]]:
    carried = done_already or {}
    sessions: dict[str, list[SessionResult]] = {
        name: list(carried.get(name, [])) for name in names
    }
    #: What a resumed batch must not pay for twice, keyed the way a session is
    #: identified: one architecture, one target, one seed.
    completed = {
        (name, s.target_id, s.seed) for name, rows in sessions.items() for s in rows
    }
    total = len(names) * len(targets) * seeds
    done = len(completed)
    skipped = done
    if skipped:
        print(f"  resuming: {skipped} of {total} sessions already on disk, not re-run")
    started_at = time.perf_counter()

    for name in names:
        for target in targets:
            for seed_offset in range(seeds):
                seed = config.seed + seed_offset
                if (name, target.item_id, seed) in completed:
                    # Already run and already paid for, in a batch that did not
                    # survive to write its run file. Skipped in silence: the
                    # count below reports how many, once.
                    continue
                # One tracer per session, shared by the router, the tools and
                # the turn loop so the spans form one tree (D10).
                tracer = Tracer()
                tools.tracer = tracer
                architecture = build_architecture(
                    name,
                    tools,
                    vocabulary,
                    config,
                    tracer,
                    backend=agent_backend,
                    menu_order=menu_order,
                    hosted=hosted,
                    meter=meter,
                )
                # Build the graph before the session starts. The first
                # langgraph import costs ~800 ms and was landing inside turn
                # one, where it was indistinguishable from a slow model.
                if hasattr(architecture, "warm"):
                    architecture.warm()
                shopper = build_shopper(shopper_kind, target, seed, config, shopper_model)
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
                # Every 25 was fine for a V0/V1 pilot at seconds per session.
                # V3 runs at minutes per session -- 4.5 hours for 60 -- and at
                # that pace a count that moves three times is indistinguishable
                # from a hang, which cost an hour of diagnosis to rule out.
                if done % 5 == 0 or done == total:
                    # Written as we go, not only at the end. Two hosted rungs
                    # died at 95/120 and 105/120 on 2026-12-01 and lost every
                    # session they had already paid for, because the run file
                    # was a single write after the last one. A partial file
                    # costs one serialisation per five sessions and turns a
                    # crash into a tail loss. See `partial_path_for`.
                    if checkpoint is not None:
                        checkpoint(sessions)
                    elapsed = time.perf_counter() - started_at
                    # Paced on what *this* invocation ran. A resumed batch that
                    # counted the carried sessions would report a rate it never
                    # achieved and an estimate that is wrong by that factor.
                    ran = done - skipped
                    remaining = (elapsed / ran) * (total - done) if ran else 0.0
                    print(
                        f"    {done}/{total} sessions"
                        f"   {elapsed / 60:.0f}m elapsed, ~{remaining / 60:.0f}m left"
                        f"   ({elapsed / ran:.0f}s/session)" if ran else "",
                        flush=True,
                    )
    return sessions


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    parser = argparse.ArgumentParser(description="Run the evaluation harness")
    parser.add_argument("--targets", type=int, default=60, help="targets to sample")
    parser.add_argument("--seeds", type=int, default=1, help="runs per (target, architecture)")
    parser.add_argument("--split", default="dev", choices=("dev", "held_out", "all"))
    parser.add_argument(
        "--menu",
        default="shipped",
        choices=tuple(MENU_ORDERS),
        help="tool menu ordering. 'shipped' is canonical order. 'relevance-first' is "
        "the probe's arm B, which moves search_relevance from 20.0%% to 66.7%% of "
        "refinement picks with no words changed. D49 asks whether that *scores* "
        "better, and only a session run answers it",
    )
    parser.add_argument(
        "--variants",
        default="V0,V1",
        help="comma-separated, e.g. V0,V1,V2,V3. Plain names are what ships: V1 and V2 "
        "carry the two search tools (D43) and V3 is the four-role team (D38). "
        "V1-full and V2-full carry all four tools, which is what tool parity against "
        "V3 requires (D42); V3-full is the five-role team. A V3 ablation is named for "
        "the role it switches off, relative to the full set: V3-no-critic, "
        "V3-no-preference, V3-no-talker, V3-no-intent, V3-no-retrieval. V4 is the "
        "V0/V1 router (D43, D51); its split depends on how the shopper talks, so give "
        "it --shopper llm or it routes everything to V0",
    )
    parser.add_argument("--model", default="fashion")
    parser.add_argument(
        "--shopper",
        default="scripted",
        choices=("scripted", "llm"),
        help="scripted is free and deterministic; llm needs Ollama (D8)",
    )
    parser.add_argument(
        "--shopper-model",
        default=None,
        help=f"Ollama model for --shopper llm (default {config.llm.shopper_model})",
    )
    parser.add_argument(
        "--agent-backend",
        default="fake",
        choices=("fake", "ollama", "openrouter"),
        help=f"what V1 thinks with; ollama uses {config.llm.model} (D26). "
        "openrouter is the hosted reference run and costs real money: it "
        "requires --agent-model and honours --max-spend",
    )
    parser.add_argument(
        "--agent-model",
        default="",
        help="hosted model id for --agent-backend openrouter, e.g. qwen/qwen3-32b",
    )
    parser.add_argument(
        "--talker-model",
        default="",
        help=f"hosted model id for V2's and V3's talker, or {LOCAL_TALKER!r} (the "
        "default) to keep it on the local Ollama talker so a scaling arm moves "
        "exactly one variable. "
        "V2's design is a *small* talker beside a capable reasoner, so a "
        "scaling arm should set this to the small model of the same family",
    )
    parser.add_argument(
        "--provider",
        default="",
        help="comma-separated OpenRouter providers, in order, with fallbacks OFF. "
        "One model name routes to several upstreams at several quantisations, so "
        "an unpinned run is irreproducible and nothing errors to tell you",
    )
    parser.add_argument(
        "--max-spend",
        type=float,
        default=1.0,
        help="hard ceiling in USD for this run. The router raises once it is "
        "crossed, so an agent that fails to terminate cannot run up a bill",
    )
    parser.add_argument(
        "--no-temperature",
        action="store_true",
        help="omit temperature entirely. Required for models that reject it; "
        "the run file records which arms ran without it",
    )
    parser.add_argument(
        "--reasoning",
        default="",
        help="thinking control: 'off' asks for it disabled, 'low'/'medium'/'high' "
        "set an effort. Omitted means the model's own default",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="ceiling on each completion. Two jobs: OpenRouter reserves credit "
        "against the worst case before a call runs, and a model with a 235k "
        "completion window is refused outright on that reservation while "
        "smaller ones are not; and it bounds a model that does not stop. "
        "Omitted means no ceiling, which is what the first two ladder rungs "
        "ran with -- inert for them, since neither exceeded 232 tokens",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="use only the first N targets of the split, for a smoke run",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="carry in the sessions from this run's *.partial.json and run only "
        "what is missing. A hosted arm is hours long and a provider can refuse "
        "a call at any point in it; without this, an interruption costs the whole "
        "arm and its spend a second time.",
    )
    parser.add_argument("--resample", action="store_true", help="ignore a cached targets.json")
    args = parser.parse_args(argv)

    spec = config.embedding.models[args.model]
    if not config.paths.db_path.exists():
        print(f"no catalogue at {config.paths.db_path}. Run the ingest first.")
        return 2

    hosted: HostedArm | None = None
    meter: SpendMeter | None = None
    if args.agent_backend == "openrouter":
        if not args.agent_model:
            print("--agent-backend openrouter needs --agent-model, e.g. qwen/qwen3-32b")
            return 2
        # Checked here rather than at the first model call, which lands after
        # the encoder warm and the target sampling: failing a paid run several
        # minutes in, on a missing environment variable, wastes the setup and
        # reads like a crash rather than a precondition.
        if not os.environ.get(API_KEY_ENV):
            print(
                f"--agent-backend openrouter needs {API_KEY_ENV} in the environment.\n"
                "  export it in this shell; do not put it in a tracked file."
            )
            return 2
        reasoning = None
        if args.reasoning == "off":
            reasoning = {"enabled": False}
        elif args.reasoning:
            reasoning = {"effort": args.reasoning}
        hosted = HostedArm(
            model=args.agent_model,
            talker_model=args.talker_model or LOCAL_TALKER,
            providers=tuple(p.strip() for p in args.provider.split(",") if p.strip()),
            temperature=None if args.no_temperature else 0.0,
            reasoning=reasoning,
            max_tokens=args.max_tokens,
        )
        meter = SpendMeter(args.max_spend)
        if not hosted.providers:
            print(
                "\n  WARNING: no --provider pinned. One OpenRouter model name routes to\n"
                "  several upstreams at several quantisations, so this run is not\n"
                "  reproducible and nothing will error to tell you. Fine for a smoke\n"
                "  test, wrong for a measurement."
            )
        print(f"\nhosted arm: {hosted.model} (talker {hosted.talker_model})")
        print(f"  spend ceiling: ${args.max_spend:.2f}, enforced at the router")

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
    if args.limit:
        chosen = chosen[: args.limit]
        print(f"\n  --limit {args.limit}: a smoke run, not a measurement")
    print(f"\nsplit: {args.split} ({len(chosen)} targets), {args.seeds} seed(s) each")

    vocabulary = Vocabulary.from_catalogue(config)
    names = [n.strip() for n in args.variants.split(",") if n.strip()]

    shopper_model = args.shopper_model or config.llm.shopper_model
    if args.shopper == "llm":
        print(f"shopper: {shopper_model} via Ollama (D8: a different family from the system's)")
    else:
        print("shopper: scripted (deterministic, no model calls)")
    print("agents think with: " + describe_thinker(args, config, hosted))

    # Resolved before the run, not after it, so the checkpoint below knows
    # where it is writing.
    out = args.out or (_ROOT / "eval" / "runs" / f"harness-{args.split}.json")
    partial = partial_path_for(out)
    trace_path = trace_path_for(out)
    traces: list[Tracer] = []
    # Spans are appended as sessions finish, not written once at the end, so a
    # run that dies keeps the calls it already paid for. The old file is cleared
    # here rather than at the end, because clearing it at the end would destroy
    # the spans a resumed run carried in. A fresh run starts the file empty; a
    # resumed one keeps what the earlier attempts wrote.
    if not args.resume:
        trace_path.unlink(missing_ok=True)
    flushed = 0

    def flush_traces() -> None:
        nonlocal flushed
        flushed = flush_spans(traces, trace_path, flushed)

    def checkpoint(partial_sessions: dict[str, list[SessionResult]]) -> None:
        """Keep the sessions already paid for, in case this run does not end.

        Deliberately cheap and deliberately incomplete: no aggregates, and a
        config block marked ``partial`` so nothing downstream can mistake this
        for a finished run and quote it. The reports read ``eval/runs/*.json``
        by name, so the suffix keeps it out of their way too.
        """
        save_run(
            partial,
            [s for name in names for s in partial_sessions[name]],
            config={
                "partial": True,
                "split": args.split,
                "menu": args.menu,
                "variants": names,
                "agent_model": hosted.model if hosted is not None else config.llm.model,
                "spend_usd": round(meter.spent_usd, 6) if meter is not None else 0.0,
            },
        )
        flush_traces()

    carried: dict[str, list[SessionResult]] = {}
    if args.resume and partial.exists():
        prior = json.loads(partial.read_text())
        for row in prior["sessions"]:
            carried.setdefault(row["architecture"], []).append(session_from_dict(row))
        kept = sum(len(v) for v in carried.values())
        spent_before = prior.get("config", {}).get("spend_usd", 0.0)
        print(
            f"\nresuming from {partial.name}: {kept} sessions kept "
            f"(${spent_before:.4f} already spent on them)"
        )
        if meter is not None:
            # The ceiling is a ceiling on this arm, not on this invocation. A
            # resumed run that forgot what the first attempt spent could pass
            # the cap twice over and report that it had not.
            meter.carry_in(spent_before)
            print(f"  the ${meter.ceiling_usd:.2f} ceiling counts that spend against this run")
    elif args.resume:
        print(f"\n--resume: nothing to resume from ({partial.name} is not there)")

    sessions = asyncio.run(
        run_all(
            names,
            chosen,
            tools,
            vocabulary,
            config,
            attributes,
            args.seeds,
            traces,
            shopper_kind=args.shopper,
            shopper_model=shopper_model,
            agent_backend=args.agent_backend,
            menu_order=MENU_ORDERS[args.menu],
            hosted=hosted,
            meter=meter,
            checkpoint=checkpoint,
            done_already=carried,
        )
    )

    if meter is not None:
        print(
            f"\nhosted spend: ${meter.spent_usd:.4f} of the ${meter.ceiling_usd:.2f} "
            f"ceiling, over {meter.calls} calls"
        )
        served = ", ".join(f"{name} x{n}" for name, n in sorted(meter.providers.items()))
        print(f"  served by: {served or 'provider not reported'}")
        if len(meter.providers) > 1:
            print(
                "  WARNING: more than one upstream served this run, so it mixes\n"
                "  quantisations and is not a single system. Pin --provider."
            )

    headline = (
        "scripted shopper: a floor, not evidence about agents"
        if args.shopper == "scripted"
        else f"LLM shopper ({shopper_model})"
    )
    print(f"\n--- results ({headline}) ---")
    all_rows = []
    for name in names:
        rows = aggregate_by_band(sessions[name], seed=config.seed)
        all_rows.extend(rows)
        print_aggregates(rows)

    # The caveats are assembled from what actually ran, not printed as a fixed
    # block. A stale caveat is worse than none: it gets quoted, and the reader
    # cannot tell it no longer applies.
    caveats = []
    if args.shopper == "scripted":
        caveats.append(
            "the shopper names catalogue attributes plainly, which is exactly\n"
            "      what a slot-filling pipeline is good at, so V0 is flattered here"
        )
    else:
        caveats.append(
            f"the shopper is {shopper_model}, which is more natural than the\n"
            "      scripted one but is still working from a list of attributes it\n"
            "      was handed -- it is not a recording of a person"
        )
    if {"V1", "V2"} & set(names) and args.agent_backend == "fake":
        caveats.append("the agents run on the fake LLM, so no comparison here is about agents")
    if "V2" in names:
        # Derived, never asserted. This caveat used to state flatly that Ollama
        # serves one request at a time, so V2's results arrive at talker *plus*
        # reasoner -- and it printed that beside a measured 1.63x concurrency in
        # the same run. A caveat that contradicts the run it travels with is
        # worse than none, because it is quotable.
        v2_rollups = [
            t.rollup()
            for t in traces
            if t.spans and t.spans[0].attributes.get("session.architecture") == "V2"
        ]
        ratio = statistics.median(r["model_concurrency"] for r in v2_rollups) if v2_rollups else 0.0
        if ratio > 1.05:
            caveats.append(
                f"V2's two halves did overlap -- {ratio:.2f}x concurrency measured -- so its\n"
                "      time to results is better than talker plus reasoner, but the two models\n"
                "      still contend for one GPU, so neither runs at its standalone speed"
            )
        else:
            caveats.append(
                f"V2's two halves were launched concurrently and did NOT overlap ({ratio:.2f}x\n"
                "      measured), so its time to results is talker plus reasoner -- the fan-out\n"
                "      is notional here however concurrent the code"
            )
    caveats.append(f"success means the target entered the top k at any turn, max {MAX_TURNS} turns")

    print("\n  Caveats, which travel with these numbers:")
    for caveat in caveats:
        print(f"    - {caveat}")

    if args.shopper == "llm":
        fallbacks = sum(s.shopper_fallbacks for name in names for s in sessions[name])
        false_accepts = sum(s.false_accept for name in names for s in sessions[name])
        total = sum(len(sessions[name]) for name in names)
        turns = sum(len(s.turns) for name in names for s in sessions[name])
        tokens = sum(s.shopper_tokens for name in names for s in sessions[name])
        repeats = sum(s.shopper_repeats for name in names for s in sessions[name])
        print(
            f"\n  Shopper, as apparatus: {tokens} tokens over {turns} turns,"
            f" {fallbacks} unparseable replies"
            f" ({fallbacks / turns:.1%} fell back to the script),"
            f" {false_accepts}/{total} sessions ended on a false accept,"
            f" {repeats}/{total} on a repeated utterance"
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

        # model time is *elapsed* and model work is *summed*; they differ only
        # when branches overlap, and their ratio is how much concurrency was
        # really achieved. Report it, do not assume it: a ratio near 1.0 means
        # this fan-out did not overlap, not that the server cannot overlap.
        concurrency = median("model_concurrency")
        print(
            f"  {name}: wall {median('wall_time_s') * 1000:.1f} ms"
            f"   model {median('model_time_s') * 1000:.1f} ms"
            f"   tools {median('tool_time_s') * 1000:.1f} ms"
            f"   overhead {median('overhead_s') * 1000:.1f} ms"
            f"   ({median('spans'):.0f} spans)"
        )
        if concurrency > 1.05:
            print(
                f"       model work {median('model_work_s') * 1000:.1f} ms over"
                f" {median('model_time_s') * 1000:.1f} ms elapsed"
                f" -> {concurrency:.2f}x concurrency"
            )
        else:
            print(f"       fully serialised ({concurrency:.2f}x concurrency)")
    if traces:
        flush_traces()
        print(f"  {sum(len(t.spans) for t in traces)} spans written to {trace_path.name}")
        print("\n  one example trace:")
        print("\n".join("    " + line for line in traces[-1].tree().split("\n")))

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
            "menu": args.menu,
            "seeds_per_target": args.seeds,
            "shopper": args.shopper,
            "shopper_model": shopper_model if args.shopper == "llm" else None,
            "agent_backend": args.agent_backend,
            "agent_model": (
                hosted.model
                if hosted is not None
                else config.llm.model
                if args.agent_backend == "ollama"
                else "fake"
            ),
            # What the hosted arm actually ran, not what it was asked to run:
            # the pinned provider, the resolved sampling settings and the
            # dollars spent. A reader who cannot tell which upstream served a
            # run cannot reproduce it, and a cost nobody recorded is the D59
            # failure on a run that spends real money.
            "hosted": hosted.as_dict() if hosted is not None else None,
            "spend_usd": round(meter.spent_usd, 6) if meter is not None else 0.0,
            # What actually served the calls, not what was asked for.
            "providers_seen": dict(meter.providers) if meter is not None else {},
            "variants": names,
        },
        aggregates=all_rows,
    )
    # The run finished, so the wreckage file is not wreckage. Removed only
    # here, after the real run file is on disk.
    partial.unlink(missing_ok=True)
    print(f"\n  written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
