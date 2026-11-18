"""Where session results go, and how they are summarised.

One JSON file per run, under ``eval/runs`` (gitignored). The file carries the
sessions **and** the configuration that produced them, because a metric
without its config is not reproducible and this feeds a technical report.

Aggregates come with bootstrap confidence intervals, and are reported per
difficulty band as well as overall. H4 is a claim about hard targets
specifically, so a harness that only ever printed an overall mean could not
test it.
"""

from __future__ import annotations

import datetime as dt
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from eval.harness import SUCCESS_KS, SessionResult
from eval.metrics import Interval, bootstrap_ci


@dataclass
class Aggregate:
    """Summary for one architecture over one set of sessions."""

    architecture: str
    sessions: int
    band: str = "all"
    success: dict[int, Interval] = field(default_factory=dict)
    #: The number to read: top-k held a shoe matching every stated attribute.
    satisfied: dict[int, Interval] = field(default_factory=dict)
    #: Over successful sessions only; the mean turn count of failures is a
    #: different quantity and mixing them would be meaningless.
    turns_to_success: float | None = None
    turns_to_satisfied: float | None = None
    abandoned: float = 0.0
    median_time_to_first_event: float = 0.0
    median_time_to_results: float | None = None
    mean_model_calls: float = 0.0
    mean_model_tokens: float = 0.0

    def as_dict(self) -> dict:
        return {
            "architecture": self.architecture,
            "band": self.band,
            "sessions": self.sessions,
            "success_at": {
                str(k): {"mean": v.mean, "low": v.low, "high": v.high}
                for k, v in sorted(self.success.items())
            },
            "satisfied_at": {
                str(k): {"mean": v.mean, "low": v.low, "high": v.high}
                for k, v in sorted(self.satisfied.items())
            },
            "median_turns_to_success": self.turns_to_success,
            "median_turns_to_satisfied": self.turns_to_satisfied,
            "abandoned_rate": self.abandoned,
            "median_time_to_first_event_s": self.median_time_to_first_event,
            "median_time_to_results_s": self.median_time_to_results,
            "mean_model_calls": self.mean_model_calls,
            "mean_model_tokens": self.mean_model_tokens,
        }


def aggregate(sessions: list[SessionResult], band: str = "all", seed: int = 17) -> Aggregate | None:
    if not sessions:
        return None

    first_events = [
        t.time_to_first_event for s in sessions for t in s.turns if t.time_to_first_event
    ]
    results_times = [
        t.time_to_results for s in sessions for t in s.turns if t.time_to_results is not None
    ]
    successful = [s.turns_to_success for s in sessions if s.turns_to_success is not None]
    satisfied_turns = [s.turns_to_satisfied for s in sessions if s.turns_to_satisfied is not None]

    return Aggregate(
        architecture=sessions[0].architecture,
        band=band,
        sessions=len(sessions),
        success={
            k: bootstrap_ci([float(s.success_at(k)) for s in sessions], seed=seed)
            for k in SUCCESS_KS
        },
        satisfied={
            k: bootstrap_ci([float(s.satisfied_at(k)) for s in sessions], seed=seed)
            for k in SUCCESS_KS
        },
        turns_to_success=statistics.median(successful) if successful else None,
        turns_to_satisfied=statistics.median(satisfied_turns) if satisfied_turns else None,
        abandoned=sum(1 for s in sessions if s.done_reason == "abandoned") / len(sessions),
        median_time_to_first_event=statistics.median(first_events) if first_events else 0.0,
        median_time_to_results=statistics.median(results_times) if results_times else None,
        mean_model_calls=statistics.mean(s.model_calls for s in sessions),
        mean_model_tokens=statistics.mean(s.model_tokens for s in sessions),
    )


def aggregate_by_band(sessions: list[SessionResult], seed: int = 17) -> list[Aggregate]:
    """Overall plus one row per difficulty band. H4 lives in these rows."""
    rows = [aggregate(sessions, "all", seed)]
    bands: dict[str, list[SessionResult]] = {}
    for session in sessions:
        bands.setdefault(session.target_band, []).append(session)
    for band in sorted(bands):
        rows.append(aggregate(bands[band], band, seed))
    return [row for row in rows if row is not None]


def save_run(
    path: Path,
    sessions: list[SessionResult],
    config: dict,
    aggregates: list[Aggregate] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "config": config,
        "aggregates": [a.as_dict() for a in (aggregates or [])],
        "sessions": [s.as_dict() for s in sessions],
    }
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_run(path: Path) -> dict:
    return json.loads(path.read_text())


def print_aggregates(rows: list[Aggregate]) -> None:
    for row in rows:
        label = f"{row.architecture} [{row.band}, {row.sessions} sessions]"
        print(f"\n  {label}")
        for k, interval in sorted(row.satisfied.items()):
            print(f"    satisfied@{k:<3} {interval}   (a shoe matching every stated attribute)")
        for k, interval in sorted(row.success.items()):
            print(f"    exact-item@{k:<2} {interval}")
        turns = "n/a" if row.turns_to_satisfied is None else f"{row.turns_to_satisfied:.1f}"
        exact = "n/a" if row.turns_to_success is None else f"{row.turns_to_success:.1f}"
        print(f"    median turns to satisfied (k=5): {turns}   to exact item: {exact}")
        print(f"    abandoned (shopper ran out of things to say): {row.abandoned:.0%}")
        to_results = (
            "n/a"
            if row.median_time_to_results is None
            else f"{row.median_time_to_results * 1000:.1f} ms"
        )
        print(
            f"    median time to first event: {row.median_time_to_first_event * 1000:.1f} ms"
            f"   to results: {to_results}"
        )
        if row.mean_model_calls:
            print(
                f"    model calls/session: {row.mean_model_calls:.1f}"
                f"   tokens/session: {row.mean_model_tokens:.0f}"
            )
