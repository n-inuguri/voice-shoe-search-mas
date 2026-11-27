"""V4: route each turn to the cheap pipeline or the expensive agent.

**Not the V4 the architecture doc specifies.** That one sent simple turns to V0
and complex ones to V2 or V3, and it was dropped: the re-validation's gate,
fixed in writing before the numbers existed, asked for any variant to beat V1
at p < 0.05 and none did. A router whose expensive branch is not better can
only lose -- it adds a classifier's mistakes and latency for no upside. So V4
routes between V0 and V1, which is the one pair with a measured difference
worth trading on: the shipped V1 beats V0 by +0.267 at k=1, 19 paired wins to 3
(p=0.0009), and costs ~85x, 35.5 ms against 3,022 ms to first event. Both halves
are `pilot-dev-negation-fixed.json`, the same run, which is the point: an earlier
version of this docstring paired a delta measured on the *four-tool* V1 with
latencies from a third run (D53). That makes H6 answerable, which the
original V4 no longer could.

**It worked, and that is not the usual outcome here.** On the dev split, 60
sessions and 438 turns with the LLM shopper, V4 **ties V1** at every k and on
both metrics: satisfied@1 0.750 against 0.733 (8-7 paired, p=1.0000), @5 0.950
against 0.967, and constraint precision@5 0.597 against 0.603 (-0.007
[-0.073, +0.060], not separated). It **beats V0** at @1 0.750 against 0.467,
20-3, p=0.0005. And it costs about half: 7.7 calls per session against 14.0,
2,145 tokens against 3,695, mean turn to results 1,618.7 ms against 3,030.1 ms.
The classifier sends 47.3% of turns to V0 and 52.7% to V1, for 0.92 ms in total
across all 438 turns. Read the mean and not the median, which shows only 19%
because more than half the turns sit in the V1 branch (D54).

**The classifier makes no model call, and that is the whole design.** A router
that asks a model which branch to take has already paid the expensive branch's
price before it chooses; it could only ever be V1 plus overhead. So the
decision has to come from something free, and the MAST labelling handed it
over: V0's characteristic failure is showing the **same page again** -- a
byte-identical result list on 55.5% of its turns, against V1's 7.1%. That is
not random. It happens when V0's parse finds nothing new to search with, and
V0's parse is a vocabulary lookup costing microseconds.

So: parse the turn; if it adds or changes a constraint, V0 can make progress
and gets the turn; if it does not, V0 would repeat itself and V1 gets it. The
router predicts the baseline's failure rather than guessing at difficulty.

**Both branches see every turn.** V0 keeps slot state of its own, so a V0 that
only saw the turns routed to it would answer later turns from a stale picture.
The router therefore parses every utterance and keeps the standing slots itself
-- which it must do anyway, because that parse *is* the classifier. V1 reads
its history from ``SessionState``, which both branches share.

**Framework-free, which is a deviation from D13 and recorded as one.** D13 puts
V1 to V4 on LangGraph so the comparison is not confounded by frameworks. V4
makes no model call, holds no orchestration state and has no fan-out: its
entire logic is choosing which already-orchestrated architecture runs, and both
branches keep whatever framework they had. Wrapping one conditional in a graph
would add the +0.80 ms per turn the D13 spike measured and would make V4's own
overhead -- the number H6 is about -- harder to read, not easier.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from shoesearch.agents.interface import Architecture, Event, SessionState, Utterance
from shoesearch.agents.v0_pipeline import Intent, Slots, Vocabulary, classify, extract_slots
from shoesearch.tracing.spans import NullTracer, SpanKind, Tracer

#: Intents V0 answers from a template, with no retrieval and no model. Sending
#: these to V1 would buy nothing and cost a model call.
TEMPLATED = (Intent.ACCEPT, Intent.GREET)


class RouteDecision:
    """Why a turn went where it did. Kept for the trace and for the report."""

    __slots__ = ("branch", "reason", "slots_added")

    def __init__(self, branch: str, reason: str, slots_added: tuple[str, ...] = ()) -> None:
        self.branch = branch
        self.reason = reason
        self.slots_added = slots_added

    def __repr__(self) -> str:  # pragma: no cover - debugging only
        return f"RouteDecision({self.branch!r}, {self.reason!r}, {self.slots_added!r})"


def decide(utterance: str, standing: Slots, vocabulary: Vocabulary) -> RouteDecision:
    """Choose a branch from the utterance alone. Pure, and free.

    Three cases, in order:

    1. A greeting or an acceptance is a template. V0 answers it instantly and
       V1 would charge a model call to say the same thing.
    2. The parse adds or changes a constraint: V0 has something new to search
       with, so it will not repeat its last page. Cheap branch.
    3. Anything else -- an empty parse, or one that restates what is already
       standing. This is exactly the state in which V0 shows the same ten shoes
       again, and it is where V1's ~100x cost is actually buying something.
    """
    intent = classify(utterance)
    if intent in TEMPLATED:
        return RouteDecision("V0", f"templated intent ({intent.value})")

    parsed = extract_slots(utterance, vocabulary)
    if parsed.is_empty():
        return RouteDecision("V1", "nothing in the vocabulary matched")

    merged = standing.merge(parsed)
    if merged == standing:
        return RouteDecision("V1", "parse restates what is already standing")

    added = tuple(
        slot for slot, value in merged.filled().items() if standing.filled().get(slot) != value
    )
    return RouteDecision("V0", "parse adds a constraint", added)


class _BranchCost:
    """Reads ``call_count`` and ``total_tokens`` across both branches.

    A thin view rather than a counter, so it cannot drift from the routers it
    reports on, and so a branch without a router (V0 makes no model call)
    contributes zero rather than raising.
    """

    def __init__(self, cheap: object, capable: object) -> None:
        self._routers = tuple(r for r in (cheap, capable) if r is not None)

    @property
    def call_count(self) -> int:
        return sum(getattr(r, "call_count", 0) for r in self._routers)

    @property
    def total_tokens(self) -> int:
        return sum(getattr(r, "total_tokens", 0) for r in self._routers)


class V4Router:
    """One classifier, two architectures, no model call of its own."""

    name = "V4"

    def __init__(
        self,
        cheap: Architecture,
        capable: Architecture,
        vocabulary: Vocabulary,
        tracer: Tracer | None = None,
    ) -> None:
        self.cheap = cheap
        self.capable = capable
        self.vocabulary = vocabulary
        self.tracer: Tracer = tracer or NullTracer()
        #: Standing slots per session id, kept by the router because the
        #: classifier needs them and V0 must not go stale.
        self._standing: dict[str, Slots] = {}
        #: Every decision made, in order. The harness reports over these.
        self.decisions: list[RouteDecision] = []

    @property
    def router(self) -> _BranchCost:
        """The two branches' model spend, summed, for the harness to read.

        The harness reads ``architecture.router.call_count`` to fill a
        session's cost (``eval/harness.py``). V4 owns no router: its spend
        lives in whichever branch the classifier picked, so without this the
        run file recorded **0 calls and 0 tokens for every V4 session**, which
        is a number that looks measured and is not. The classifier itself is
        free by design, so summing the branches is the whole cost.
        """
        return _BranchCost(
            getattr(self.cheap, "router", None), getattr(self.capable, "router", None)
        )

    def standing_for(self, session: SessionState) -> Slots:
        return self._standing.get(session.session_id, Slots())

    async def respond(self, session: SessionState, utterance: Utterance) -> AsyncIterator[Event]:
        standing = self.standing_for(session)
        decision = decide(utterance.text, standing, self.vocabulary)
        self.decisions.append(decision)

        # Keep the router's picture current whichever way the turn goes, so a
        # V0 that has been skipped for three turns still knows what was asked.
        self._standing[session.session_id] = standing.merge(
            extract_slots(utterance.text, self.vocabulary)
        )

        with self.tracer.span(
            "router.decide",
            kind=SpanKind.INTERNAL,
            **{
                "route.branch": decision.branch,
                "route.reason": decision.reason,
                "route.slots_added": ",".join(decision.slots_added) or "none",
            },
        ):
            branch = self.cheap if decision.branch == "V0" else self.capable

        async for event in branch.respond(session, utterance):
            yield event

    def routing_summary(self) -> dict[str, object]:
        """Counts for the report: how the classifier spent the session."""
        total = len(self.decisions)
        if not total:
            return {"turns": 0}
        to_cheap = sum(1 for d in self.decisions if d.branch == "V0")
        reasons: dict[str, int] = {}
        for decision in self.decisions:
            reasons[decision.reason] = reasons.get(decision.reason, 0) + 1
        return {
            "turns": total,
            "to_v0": to_cheap,
            "to_v1": total - to_cheap,
            "share_cheap": to_cheap / total,
            "reasons": reasons,
        }
