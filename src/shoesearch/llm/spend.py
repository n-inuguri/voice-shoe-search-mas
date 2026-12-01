"""A hard ceiling on what a run may spend, enforced at the router.

**Why this exists.** The project's second hard constraint is a 100 USD cap
across all hosted work, with the standing rule that nothing is ever left
running unattended. Every local run cost nothing, so there was no budget to
enforce and no code to enforce it. The hosted reference run is the first spend,
and the thing it is most exposed to is not a wrong price: it is an unattended
loop. An agent that fails to terminate, a shopper that never says it is
satisfied, a retry that does not back off -- each of those is a defect the
harness has already had at least once locally, where the only cost was time.

**Where it goes, and why there.** Every model call passes through
``ModelRouter`` by construction, which is the invariant CLAUDE.md states and
the reason the trace is complete. That makes the router the one place a budget
cannot be bypassed by a new caller or a new architecture. A ceiling checked in
the harness loop would miss a variant that calls the router from inside a
LangGraph node, and V2, V3 and V4 all do.

**It raises rather than returns.** A soft signal would be swallowed by the
``run_tool`` fallback path, which turns an exception into a recorded failure
and keeps the session going -- correct behaviour for a bad tool call and
exactly wrong for a budget. ``SpendExceeded`` is deliberately not an exception
the harness catches.
"""

from __future__ import annotations


class SpendExceeded(RuntimeError):
    """Raised once a run has spent its ceiling. Not caught by the harness."""


class SpendMeter:
    """Accumulates reported cost and raises once the ceiling is crossed.

    The ceiling is checked **after** adding each call, so the run stops on the
    call that crosses it rather than before: the money for that call is already
    spent by the time the provider reports it, and pretending otherwise would
    under-report the total. The recorded figure is therefore always the true
    amount spent, which is the number that goes against the cap.
    """

    def __init__(self, ceiling_usd: float) -> None:
        if ceiling_usd < 0:
            raise ValueError("a spend ceiling cannot be negative")
        self.ceiling_usd = float(ceiling_usd)
        self.spent_usd = 0.0
        self.calls = 0
        #: Every upstream that actually served a call, with its share. One
        #: model name can route to several providers at several
        #: quantisations, so a run that records only what it *asked* for
        #: cannot be reproduced. This records what it *got*.
        self.providers: dict[str, int] = {}

    def record(self, cost_usd: float, provider: str = "") -> None:
        """Add one call's reported cost, raising if that crosses the ceiling."""
        self.spent_usd += float(cost_usd or 0.0)
        self.calls += 1
        if provider:
            self.providers[provider] = self.providers.get(provider, 0) + 1
        if self.spent_usd > self.ceiling_usd:
            raise SpendExceeded(
                f"spend ceiling crossed: ${self.spent_usd:.4f} of ${self.ceiling_usd:.2f} "
                f"after {self.calls} calls. Nothing is retried automatically; raise the "
                f"ceiling deliberately or reduce the scope."
            )

    def carry_in(self, spent_usd: float) -> None:
        """Account for money a previous, interrupted attempt already spent.

        The ceiling is a ceiling on the *arm*, not on one invocation of it. A
        resumed run that started its meter at zero could spend the cap a
        second time and report truthfully that it had not. This adds the
        spend without counting a call, because no call was made here: folding
        it through ``record`` would invent one and make the per-call figures
        wrong by exactly that much.
        """
        self.spent_usd += float(spent_usd or 0.0)
        if self.spent_usd > self.ceiling_usd:
            raise SpendExceeded(
                f"a previous attempt already spent ${self.spent_usd:.4f} of the "
                f"${self.ceiling_usd:.2f} ceiling. Raise it deliberately."
            )

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.ceiling_usd - self.spent_usd)

    def __repr__(self) -> str:
        return (
            f"SpendMeter(spent=${self.spent_usd:.4f}, ceiling=${self.ceiling_usd:.2f}, "
            f"calls={self.calls})"
        )
