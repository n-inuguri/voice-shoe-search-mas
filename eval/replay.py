"""Replay a recorded session, so the ladder can be watched instead of read.

Section 4.9 of the report says the specialist team's gap to the single agent
rises with the thinker. That is four numbers in a table. This turns the same
run files into something a person can watch: two arms side by side, the same
target, the same opening sentence, stepping turn by turn through the pages
each one actually put in front of the shopper.

**It costs nothing and needs no credit**, which is the point. The hosted arms
cannot be re-run -- the account's balance is spent and buying more needs an
approval that was declined mid-milestone -- but every turn they produced is on
disk, including the pages, so the comparison is still demonstrable.

Like every other report here, this reads the run files at render time and
quotes nothing (D53). The per-turn score is recomputed from ``shown`` by the
same ``constraint_precision_at_k`` the gate uses, so a viewer cannot drift
away from the table it illustrates.

**Everything is restricted to one seed.** The hosted arms ran ``HOSTED_SEED``
only, and putting a three-seed local session beside a one-seed hosted one
would show a difference in evidence as a difference in result.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval import hosted_report as hr
from eval.metrics import constraint_precision_at_k

ROOT = Path(__file__).resolve().parents[1]

#: The page depth the gate scores, so the grid shows exactly what is counted.
#: A replay that showed ten tiles beside a precision@5 would invite the viewer
#: to check the number against the wrong five.
K = 5

#: Every architecture the held-out batch ran, in the order they were built.
#: The ladder arms carry only the three that ran under tool parity, because
#: that is the comparison the hosted money was spent on; this is the other
#: question people ask, which is what the five architectures do differently on
#: one target. Both are answered from run files already on disk.
ALL_VARIANTS = ("V0", "V1", "V1-full", "V2-full", "V3", "V4")

#: The label for the arm carrying all of them. Named for what it holds rather
#: than for its thinker, because V0 makes no model call at all and filing it
#: under a model name would be a quiet untruth.
LOCAL_ALL = "all architectures (local)"


@dataclass(frozen=True)
class Arm:
    """One rung of the ladder, with the sessions it recorded."""

    label: str
    thinker: str
    hosted: bool
    sessions: list[dict] = field(default_factory=list, compare=False)

    @property
    def variants(self) -> list[str]:
        return sorted({s["architecture"] for s in self.sessions})

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "thinker": self.thinker,
            "hosted": self.hosted,
            "variants": self.variants,
            "sessions": len(self.sessions),
        }


def _seeded(sessions: list[dict]) -> list[dict]:
    return [s for s in sessions if s.get("seed") == hr.HOSTED_SEED]


def load_arms(root: Path | None = None) -> dict[str, Arm]:
    """Every rung with a finished run file, local first then up the ladder.

    A rung whose file is missing is absent rather than empty: the viewer
    offers what was actually run. Partial files are not read, for the reason
    ``hosted_report`` does not read them either.

    The last arm is not a rung. It carries all six architectures from the same
    held-out batch, so the viewer answers "what do V0 to V4 do differently"
    as well as "what does a bigger thinker buy". It is appended rather than
    inserted so the ladder's default comparison is unchanged.
    """
    root = root or ROOT
    arms: dict[str, Arm] = {}

    local = _seeded(hr.load_local().get("sessions", []))
    if local:
        arms["qwen3:8b (local)"] = Arm("qwen3:8b (local)", "qwen3:8b", False, local)

    for name, relative in hr.ARMS:
        path = root / relative
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        sessions = _seeded(data["sessions"])
        if not sessions:
            continue
        thinker = data["config"].get("agent_model") or name
        arms[name] = Arm(name, thinker, True, sessions)

    every = load_all_variants(root)
    if every:
        arms[LOCAL_ALL] = Arm(LOCAL_ALL, "qwen3:8b, and none in V0", False, every)
    return arms


def load_all_variants(root: Path | None = None) -> list[dict]:
    """Held-out sessions for every architecture, at the one shared seed.

    Restricted to ``HOSTED_SEED`` like everything else here, which costs
    nothing: all six ran the same 40 targets at that seed, so each pair is
    still paired on target.
    """
    root = root or ROOT
    sessions: list[dict] = []
    for variant in ALL_VARIANTS:
        path = root / f"eval/runs/heldout-{variant}.json"
        if not path.exists():
            continue
        sessions.extend(_seeded(json.loads(path.read_text())["sessions"]))
    return sessions


def find(arm: Arm, variant: str, target_id: str) -> dict | None:
    for session in arm.sessions:
        if session["architecture"] == variant and session["target_id"] == target_id:
            return session
    return None


def best_page(session: dict, attributes: Any) -> float | None:
    """The session's best page, which is the number the gate compares."""
    scores = [
        score
        for turn in session["turns"]
        if (
            score := constraint_precision_at_k(
                turn.get("shown") or [], session.get("target_constraints") or {}, attributes, K
            )
        )
        is not None
    ]
    return max(scores) if scores else None


def compare(
    left: Arm, right: Arm, variant_left: str, variant_right: str, attributes: Any
) -> list[dict]:
    """Targets both arms ran, ranked by how far apart they ended up.

    Ranked rather than listed because the interesting demo is not a random
    target: it is one where the two arms disagree, and which target that is
    was found here rather than chosen by eye.
    """
    rows = []
    for session in left.sessions:
        if session["architecture"] != variant_left:
            continue
        target_id = session["target_id"]
        other = find(right, variant_right, target_id)
        if other is None:
            continue
        a, b = best_page(session, attributes), best_page(other, attributes)
        if a is None or b is None:
            continue
        rows.append(
            {
                "target_id": target_id,
                "band": session.get("target_band"),
                "left": round(a, 3),
                "right": round(b, 3),
                "gap": round(a - b, 3),
                "constraints": session.get("target_constraints") or {},
            }
        )
    return sorted(rows, key=lambda r: (-r["gap"], r["target_id"]))


def turns(session: dict, attributes: Any) -> list[dict]:
    """Every turn as the viewer shows it: what was said, and what came back.

    ``satisfies`` per tile rather than only the page score, because the score
    is the thing being explained. A viewer who can see which four of five
    tiles are wrong does not have to take 0.600 on trust.
    """
    constraints = session.get("target_constraints") or {}
    target_id = session["target_id"]
    out = []
    for turn in session["turns"]:
        shown = (turn.get("shown") or [])[:K]
        items = []
        for rank, item_id in enumerate(shown, start=1):
            attrs = attributes.get(item_id)
            items.append(
                {
                    "id": item_id,
                    "rank": rank,
                    "is_target": item_id == target_id,
                    "satisfies": bool(attrs.satisfies_all(constraints)) if attrs else None,
                    "material": list(getattr(attrs, "material", []) or []),
                    "closure": list(getattr(attrs, "closure", []) or []),
                    "gender": list(getattr(attrs, "gender", []) or []),
                    "sub_category": getattr(attrs, "sub_category", None),
                }
            )
        score = constraint_precision_at_k(turn.get("shown") or [], constraints, attributes, K)
        out.append(
            {
                "turn": turn.get("turn"),
                "utterance": turn.get("utterance"),
                "strategy": turn.get("strategy"),
                "spoken": list(turn.get("spoken") or []),
                "precision": None if score is None else round(score, 3),
                "ms": round((turn.get("time_to_results") or 0.0) * 1000),
                "items": items,
            }
        )
    return out


def session_view(arm: Arm, variant: str, target_id: str, attributes: Any) -> dict | None:
    session = find(arm, variant, target_id)
    if session is None:
        return None
    return {
        "arm": arm.label,
        "thinker": arm.thinker,
        "hosted": arm.hosted,
        "variant": variant,
        "target_id": target_id,
        "band": session.get("target_band"),
        "constraints": session.get("target_constraints") or {},
        "satisfied_at": session.get("satisfied_at") or {},
        "best_page": best_page(session, attributes),
        "model_calls": session.get("model_calls"),
        "turns": turns(session, attributes),
    }
