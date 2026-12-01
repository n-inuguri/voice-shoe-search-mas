"""Run sessions: one shopper, one architecture, one hidden target.

This is the piece every variant V0 to V4 is compared through, so it holds no
knowledge of any of them. It drives the ``Architecture`` protocol, records what
happened, and stops. Anything it had to special-case for one variant would be
a difference in measurement masquerading as a difference in result.

Success is recorded two ways, and the second is the one to read.

**Exact-item success** follows the protocol in architecture.md section 6: the
target shoe itself is among the top k shown at **any** turn, k=5 primary. At
any turn, not the last one, so a run that finds the shoe and then moves on is
not punished for it.

**Satisfied@k** asks whether the top k contained *any* shoe matching every
attribute the target was described by. That is what a shopper would accept:
they came for leather heels with a buckle, not for one particular SKU out of
50,066. The first harness run scored exact-item success 0.000 for every
variant across 36 sessions, which is the honest answer to the question asked
and completely useless for comparing V0 against V4 -- a metric with no
resolution cannot test H3, H4 or H6. This is the same miscalibration D17
corrected in the retrieval benchmark, and it is corrected the same way: keep
the strict number on the record, and report alongside it the number the
catalogue makes achievable.

Latency is recorded per turn and split in two, because they answer different
questions. Time to first event is what the shopper waits before anything
happens at all, which is the quantity H3 is about. Time to results is when the
shoes actually appear.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from eval.query_sets import ItemAttributes
from eval.shopper import Shopper
from eval.targets import DESCRIBABLE
from shoesearch.agents.interface import (
    Architecture,
    Done,
    DoneReason,
    SessionState,
    ShowResults,
    Speak,
    Utterance,
)
from shoesearch.tracing import NullTracer, SpanKind, Tracer
from shoesearch.tracing.spans import APPARATUS_ATTRIBUTE

#: Session length cap, from the protocol.
MAX_TURNS = 8
#: Primary k for success@k, and the others reported alongside it.
SUCCESS_KS = (1, 5, 10)


@dataclass
class TurnRecord:
    turn: int
    utterance: str
    shown: list[str] = field(default_factory=list)
    strategy: str = ""
    spoken: list[str] = field(default_factory=list)
    #: Seconds from the call to the first event of any kind.
    time_to_first_event: float = 0.0
    #: Seconds from the call to the ShowResults event, if there was one.
    time_to_results: float | None = None
    target_rank: int | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class SessionResult:
    """One (target, architecture, seed) session."""

    session_id: str
    architecture: str
    target_id: str
    target_band: str
    seed: int
    turns: list[TurnRecord] = field(default_factory=list)
    done_reason: str | None = None
    #: Turn number at which the target itself first appeared within each k.
    first_hit_turn: dict[int, int] = field(default_factory=dict)
    #: Turn at which some shoe matching every stated attribute appeared.
    first_satisfied_turn: dict[int, int] = field(default_factory=dict)
    #: What the target was described by, so the run file is self-contained.
    target_constraints: dict[str, list[str]] = field(default_factory=dict)
    model_calls: int = 0
    model_tokens: int = 0
    #: The shopper's own model spend, kept apart from the architecture's. A
    #: simulated shopper is measurement apparatus: folding its tokens into
    #: ``model_tokens`` would charge V0 -- which makes no model call at all --
    #: for the cost of being evaluated.
    shopper_calls: int = 0
    shopper_tokens: int = 0
    #: Turns where the shopper's reply could not be parsed and the scripted
    #: understudy answered instead. Many of these means the run is reporting
    #: on the parser rather than on the architecture.
    shopper_fallbacks: int = 0
    #: The shopper said "that's the one" when the target was not on the grid.
    #: A real outcome, recorded rather than scored as a win.
    false_accept: bool = False
    #: Turns the shopper spent restating something it had already said.
    shopper_repeats: int = 0

    def success_at(self, k: int) -> bool:
        return k in self.first_hit_turn

    def satisfied_at(self, k: int) -> bool:
        return k in self.first_satisfied_turn

    @property
    def turns_to_success(self) -> int | None:
        """Turns taken to first show the target within the primary k."""
        return self.first_hit_turn.get(5)

    @property
    def turns_to_satisfied(self) -> int | None:
        return self.first_satisfied_turn.get(5)

    def as_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "architecture": self.architecture,
            "target_id": self.target_id,
            "target_band": self.target_band,
            "seed": self.seed,
            "done_reason": self.done_reason,
            "target_constraints": self.target_constraints,
            "first_hit_turn": {str(k): v for k, v in sorted(self.first_hit_turn.items())},
            # Written out in full, not left to be inferred from `satisfied_at`.
            # That flag says only *whether* a k was ever satisfied; the turn it
            # happened on survives only for k=5, via `turns_to_satisfied`. A
            # resumed run rebuilding this from the flags would be quietly lossy
            # at every other k, which is the defect class this project keeps
            # finding. Additive: nothing that reads these files breaks.
            "first_satisfied_turn": {
                str(k): v for k, v in sorted(self.first_satisfied_turn.items())
            },
            "success_at": {str(k): self.success_at(k) for k in SUCCESS_KS},
            "satisfied_at": {str(k): self.satisfied_at(k) for k in SUCCESS_KS},
            "turns_to_success": self.turns_to_success,
            "turns_to_satisfied": self.turns_to_satisfied,
            "turn_count": len(self.turns),
            "model_calls": self.model_calls,
            "model_tokens": self.model_tokens,
            "shopper_calls": self.shopper_calls,
            "shopper_tokens": self.shopper_tokens,
            "shopper_fallbacks": self.shopper_fallbacks,
            "false_accept": self.false_accept,
            "shopper_repeats": self.shopper_repeats,
            "turns": [t.as_dict() for t in self.turns],
        }


def session_from_dict(data: dict) -> SessionResult:
    """Rebuild a session from its run-file form, for resuming a batch.

    Exact, not approximate: every dataclass field is read back from the key
    that stores it. The derived keys (`success_at`, `satisfied_at`,
    `turns_to_*`, `turn_count`) are ignored, because they are recomputed from
    the fields and a disagreement between the two would be unnoticeable.
    """
    if "first_satisfied_turn" not in data:
        # Written before 2026-12-01, when only the derived `satisfied_at`
        # flags were stored. Defaulting to an empty dict here would read every
        # such session as satisfied@k False at every k, and nothing downstream
        # would notice: the aggregates would simply be wrong and plausible.
        # Refusing is the only safe reading of a file that does not say.
        raise ValueError(
            f"session {data.get('session_id')!r} predates `first_satisfied_turn` "
            "being written out, so its satisfied@k cannot be recovered. Re-run "
            "the arm rather than resuming it."
        )
    return SessionResult(
        session_id=data["session_id"],
        architecture=data["architecture"],
        target_id=data["target_id"],
        target_band=data["target_band"],
        seed=int(data["seed"]),
        turns=[TurnRecord(**t) for t in data.get("turns", [])],
        done_reason=data.get("done_reason"),
        first_hit_turn={int(k): v for k, v in (data.get("first_hit_turn") or {}).items()},
        first_satisfied_turn={
            int(k): v for k, v in (data.get("first_satisfied_turn") or {}).items()
        },
        target_constraints=data.get("target_constraints") or {},
        model_calls=data.get("model_calls", 0),
        model_tokens=data.get("model_tokens", 0),
        shopper_calls=data.get("shopper_calls", 0),
        shopper_tokens=data.get("shopper_tokens", 0),
        shopper_fallbacks=data.get("shopper_fallbacks", 0),
        false_accept=data.get("false_accept", False),
        shopper_repeats=data.get("shopper_repeats", 0),
    )


async def run_session(
    architecture: Architecture,
    shopper: Shopper,
    attributes: dict[str, ItemAttributes],
    target_band: str = "unknown",
    seed: int = 17,
    max_turns: int = MAX_TURNS,
    session_id: str | None = None,
    tracer: Tracer | None = None,
) -> SessionResult:
    """Drive one conversation to success, to Done, or to the turn limit."""
    name = getattr(architecture, "name", type(architecture).__name__)
    result = SessionResult(
        session_id=session_id or f"{name}-{shopper.target_id}-{seed}",
        architecture=name,
        target_id=shopper.target_id,
        target_band=target_band,
        seed=seed,
    )
    # What a shopper would accept: any shoe matching how the target was
    # described, not only the target's own row.
    target = attributes.get(shopper.target_id)
    constraints = (
        {slot: target.values_for(slot) for slot in DESCRIBABLE if target.values_for(slot)}
        if target is not None
        else {}
    )
    result.target_constraints = constraints

    state = SessionState(session_id=result.session_id)
    tracer = tracer or NullTracer()

    # The shopper is timed on the session's own tracer, so its cost is visible
    # in the trace rather than inferred -- but flagged as apparatus, so the
    # rollup does not charge it to the architecture.
    def _apparatus(name: str):  # noqa: ANN202
        return tracer.span(name, SpanKind.INTERNAL, **{APPARATUS_ATTRIBUTE: True})

    # The session span is the root; every turn, model call and tool call
    # hangs off it, which is what makes the overhead subtraction possible.
    with tracer.span(
        "session",
        SpanKind.SESSION,
        **{"session.architecture": name, "session.target": shopper.target_id},
    ):
        with _apparatus("shopper.opening"):
            utterance = shopper.opening()

        for turn in range(1, max_turns + 1):
            record = TurnRecord(turn=turn, utterance=utterance)
            started = time.perf_counter()
            first_seen = False
            finished: DoneReason | None = None

            with tracer.span("turn", SpanKind.TURN, **{"turn.number": turn}) as turn_span:
                async for event in architecture.respond(state, Utterance(text=utterance)):
                    if not first_seen:
                        record.time_to_first_event = time.perf_counter() - started
                        first_seen = True
                    if isinstance(event, Speak):
                        record.spoken.append(event.text)
                    elif isinstance(event, ShowResults):
                        record.time_to_results = time.perf_counter() - started
                        record.shown = [hit.item_id for hit in event.hits]
                        record.strategy = event.strategy
                    elif isinstance(event, Done):
                        finished = event.reason
                turn_span.set(**{"turn.results": len(record.shown)})

            if record.shown:
                for position, item_id in enumerate(record.shown, start=1):
                    if item_id == shopper.target_id:
                        record.target_rank = position
                        break
                for k in SUCCESS_KS:
                    if k not in result.first_hit_turn and shopper.target_id in record.shown[:k]:
                        result.first_hit_turn[k] = turn
                    # `constraints` must be non-empty: satisfies_all({}) is
                    # vacuously true and would hand every session a free win.
                    if (
                        constraints
                        and k not in result.first_satisfied_turn
                        and any(
                            item_id in attributes and attributes[item_id].satisfies_all(constraints)
                            for item_id in record.shown[:k]
                        )
                    ):
                        result.first_satisfied_turn[k] = turn

            result.turns.append(record)

            if finished is not None:
                result.done_reason = str(finished)
                break

            with _apparatus("shopper.react"):
                reply = shopper.react(record.shown, attributes)
            if reply is None:
                gave_up = getattr(shopper, "gave_up", False)
                result.done_reason = str(DoneReason.ABANDONED if gave_up else DoneReason.SATISFIED)
                break
            utterance = reply
        else:
            result.done_reason = str(DoneReason.TURN_LIMIT)

    router = getattr(architecture, "router", None)
    if router is not None:
        result.model_calls = getattr(router, "call_count", 0)
        result.model_tokens = getattr(router, "total_tokens", 0)

    # Read through duck typing rather than a second protocol: a scripted
    # shopper has none of these, and absence must read as zero rather than
    # force every shopper to carry fields it cannot fill.
    shopper_router = getattr(shopper, "router", None)
    if shopper_router is not None:
        result.shopper_calls = getattr(shopper_router, "call_count", 0)
        result.shopper_tokens = getattr(shopper_router, "total_tokens", 0)
    result.shopper_fallbacks = int(getattr(shopper, "fallbacks", 0))
    result.false_accept = bool(getattr(shopper, "false_accepts", 0))
    result.shopper_repeats = int(getattr(shopper, "repeats", 0))

    return result
