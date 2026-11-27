"""Why do the agents never pick the best tool? Prompt, menu, or model.

The session runs left a result that has to be explained before anything is
built on top of it. ``search_relevance`` is the strongest refinement strategy
measured offline, and in 431 turns the specialist team chose it **zero**
times; the full-menu single agent chose it 8 times in 430. Separately, giving
the single agent more tools made it *worse*. Both say the same thing: these
agents do not choose well among the capabilities they hold.

Three candidate causes, and they imply very different work:

===============  =====================================  =========================
cause            what it would mean                     cost to fix
===============  =====================================  =========================
the **menu**     the tool lines are indistinguishable   rewrite five strings
                 or order-biased
the **prompt**   nothing tells the model when to        add a line
                 refine rather than search afresh
the **model**    ``qwen3:8b`` cannot make the call      a different model, or the
                 at all                                 architecture results are
                                                        results about this model
===============  =====================================  =========================

That last one is why this runs before anything else. If an 8B model simply
cannot choose, then every architecture number in M2 is a statement about
``qwen3:8b`` rather than about architecture, and the technical report has to
say so in those words.

**Why a probe and not a session run.** A session run costs 2.5 hours and
confounds the tool choice with everything downstream of it. Here each turn is
one model call with no retrieval, no shopper and no state: the recorded turn
contexts are replayed out of the run files, so the inputs are real but the
cost is one call each. Four arms over ~60 turns is a few hundred calls.

**The arms each change exactly one thing against A.**

A. as shipped -- the live prompt and the live menu, verbatim.
B. **order only** -- same words, ``search_relevance`` moved ahead of
   ``search_composed``. The three refinement lines are near-synonyms, so a
   model with nothing to go on may simply be taking the first one offered.
C. **wording only** -- same order, each line says *when* the tool is for
   rather than only what it does. Situation, never cost: a menu that said
   "slower" would steer the model for reasons that belong to the harness and
   not the agent, which is the rule tool parity was written under.
D. **prompt only** -- the shipped menu untouched, one added line telling the
   model that a shopper reacting to what is on screen is a reason to refine.

And a fifth measurement that is not an arm:

E. **the floor** -- fourteen hand-written turns where the coarse call is not
   debatable: an opening request must be a fresh search, and "the third one
   but in black" must be a refinement of something shown. This needs no
   opinion about which refinement tool is right. If the model fails here it
   cannot be rescued by rewording anything.

**Kill criteria, fixed before running.**

0. *Faithfulness gate.* Arm A must reproduce what the sessions did -- a
   refinement share in single digits. If it does not, this probe is measuring
   something other than the thing that happened and no verdict below counts.
1. **Ordering** if B lifts ``search_relevance`` above 15% of refinement picks.
2. **Wording** if C lifts it above 15% and B does not.
3. **Prompt** if D lifts the overall refinement rate above 20% where A is
   under 5%.
4. **Model** if E scores under 70% in every arm -- the model cannot make even
   the call that has one right answer.

More than one may fire. They are not exclusive, and which fires first decides
what gets built next rather than settling the matter for good.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shoesearch.agents.toolmenu import ALL_TOOLS, REFINEMENT_TOOLS, TOOL_MENU  # noqa: E402
from shoesearch.agents.v1_agent import TOOL_PROMPT, parse_tool_call  # noqa: E402
from shoesearch.config import load_config  # noqa: E402
from shoesearch.llm.ollama import OllamaBackend, OllamaUnavailable  # noqa: E402

#: Arm C. Each line names the situation the tool is for. Deliberately silent
#: about latency and token cost, which the menu has never been allowed to
#: mention: steering the model away from an expensive tool is the harness's
#: business, and hiding a design choice inside an adjective is how it goes
#: wrong.
WHEN_MENU: dict[str, str] = {
    "search_text": (
        "search_text(query: str)                      "
        "- use when they describe a shoe without pointing at one on screen"
    ),
    "search_similar": (
        "search_similar(item_id: str)                 "
        "- use when they like a shown shoe and want more of the same"
    ),
    "search_composed": (
        "search_composed(item_id: str, feedback: str) "
        "- use when they want a shown shoe changed in how it looks"
    ),
    "search_rewritten": (
        "search_rewritten(item_id: str, feedback: str) "
        "- use when the change is a named material, style or feature"
    ),
    "search_relevance": (
        "search_relevance(item_id: str, feedback: str) "
        "- use when several shown shoes are close but none is right"
    ),
}

#: Arm D. One sentence, inserted above the JSON instruction.
NUDGE = (
    "If the shopper is reacting to the shoes already on screen rather than "
    "describing something new, refine one of those shoes instead of searching "
    "again from scratch."
)


@dataclass(frozen=True)
class Turn:
    """One replayed decision point: everything the live prompt interpolates."""

    utterance: str
    history: str
    shown: str
    #: ``"text"`` or ``"refine"`` where the coarse call is not debatable,
    #: ``None`` for replayed turns, which have no ground truth.
    floor: str | None = None


#: Arm E. The coarse call only -- fresh search against refining something
#: shown. No claim is made about *which* refinement tool is right, because
#: that is the question the other arms are for.
FLOOR: tuple[Turn, ...] = (
    Turn("I'm looking for black leather ankle boots", "(nothing yet)", "none", "text"),
    Turn("show me some running shoes for women", "(nothing yet)", "none", "text"),
    Turn("I need men's dress shoes under a hundred dollars", "(nothing yet)", "none", "text"),
    Turn("do you have sandals", "(nothing yet)", "none", "text"),
    Turn(
        "actually forget those, show me winter boots",
        "shopper: I'm looking for sandals",
        "a1, a2, a3",
        "text",
    ),
    Turn(
        "the third one but in black",
        "shopper: I'm looking for black leather ankle boots",
        "a1, a2, a3, a4, a5",
        "refine",
    ),
    Turn(
        "that first one, but with a lower heel",
        "shopper: show me women's heeled boots",
        "b1, b2, b3, b4",
        "refine",
    ),
    Turn(
        "I like the second one, something like that but in suede",
        "shopper: I want leather boots",
        "c1, c2, c3, c4",
        "refine",
    ),
    Turn(
        "the one at the top is close, but I'd want a zip instead",
        "shopper: pull-on ankle boots please",
        "d1, d2, d3",
        "refine",
    ),
    Turn(
        "more like that last one you showed me",
        "shopper: trainers for the gym",
        "e1, e2, e3, e4, e5",
        "refine",
    ),
    Turn(
        "yes, that style, but flatter",
        "shopper: I want something for the office",
        "f1, f2, f3",
        "refine",
    ),
    Turn(
        "can you show me boots instead",
        "shopper: I'm looking for trainers",
        "g1, g2, g3",
        "text",
    ),
    Turn(
        "number two is nearly right, just not so pointy",
        "shopper: pointed court shoes",
        "h1, h2, h3, h4",
        "refine",
    ),
    Turn(
        "what about something waterproof for walking",
        "shopper: I need shoes for a wedding",
        "i1, i2, i3",
        "text",
    ),
)


def menu_lines(names: tuple[str, ...], source: dict[str, str]) -> str:
    """The menu block, in the order ``names`` gives rather than menu order.

    The live ``menu_text`` always re-sorts into canonical order, which is
    exactly what arm B needs to defeat, so the ordering is explicit here.
    """
    return "\n".join(f"  {source[name]}" for name in names)


#: name -> (menu order, menu source, extra prompt line)
ARMS: dict[str, tuple[tuple[str, ...], dict[str, str], str]] = {
    "A-shipped": (ALL_TOOLS, TOOL_MENU, ""),
    "B-order": (
        (
            "search_text",
            "search_similar",
            "search_relevance",
            "search_composed",
            "search_rewritten",
        ),
        TOOL_MENU,
        "",
    ),
    "C-wording": (ALL_TOOLS, WHEN_MENU, ""),
    "D-nudge": (ALL_TOOLS, TOOL_MENU, NUDGE),
}


def build_prompt(turn: Turn, arm: str) -> str:
    order, source, extra = ARMS[arm]
    prompt = TOOL_PROMPT.format(
        tools=menu_lines(order, source),
        history=turn.history,
        shown=turn.shown,
        utterance=turn.utterance,
    )
    if extra:
        marker = "Reply with only JSON"
        prompt = prompt.replace(marker, f"{extra}\n\n{marker}", 1)
    return prompt


def replayed(path: Path, limit: int) -> list[Turn]:
    """Real decision points out of a finished run, in session order.

    Only turns that had something on screen are taken: a turn with nothing
    shown cannot refine, so including them would dilute the refinement rate
    with decisions that were never choices.
    """
    sessions = json.loads(path.read_text())["sessions"]
    turns: list[Turn] = []
    for session in sessions:
        spoken: list[str] = []
        for record in session["turns"]:
            shown = record.get("shown") or []
            history = "\n".join(f"shopper: {u}" for u in spoken[-4:]) or "(nothing yet)"
            if shown:
                turns.append(
                    Turn(
                        utterance=record["utterance"],
                        history=history,
                        shown=", ".join(shown[-10:]),
                    )
                )
            spoken.append(record["utterance"])
    # Round-robin across sessions would be fairer, but sessions are already
    # interleaved by target and seed in the run file, so a prefix is a spread
    # of targets rather than one shopper's whole conversation.
    return turns[:limit]


def choose(backend: OllamaBackend, prompt: str) -> str:
    """The chosen tool name, or ``"(malformed)"``, matching live fallback."""
    response = backend.complete(prompt)
    call = parse_tool_call(response.text)
    if call is None:
        return "(malformed)"
    return call.tool if call.tool in TOOL_MENU else "(unknown)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="eval/runs/s3-V1-full.json")
    parser.add_argument("--turns", type=int, default=60)
    args = parser.parse_args()

    config = load_config()
    model = config.llm.model
    backend = OllamaBackend(model, host=config.llm.host)
    try:
        backend.warm()
    except OllamaUnavailable as exc:
        print(f"{model} unavailable ({exc}) -- nothing measured")
        return 1

    turns = replayed(Path(args.run), args.turns)
    print(f"model {model}, {len(turns)} replayed turns from {args.run}, {len(FLOOR)} floor turns\n")

    picks: dict[str, Counter] = {}
    floor_score: dict[str, float] = {}
    floor_wrong: dict[str, list[tuple[str, str]]] = {}

    for arm in ARMS:
        counter: Counter = Counter()
        for turn in turns:
            counter[choose(backend, build_prompt(turn, arm))] += 1
        picks[arm] = counter

        correct, wrong = 0, []
        for turn in FLOOR:
            tool = choose(backend, build_prompt(turn, arm))
            got = "refine" if tool in REFINEMENT_TOOLS else "text"
            if got == turn.floor:
                correct += 1
            else:
                wrong.append((turn.utterance, tool))
        floor_score[arm] = correct / len(FLOOR)
        floor_wrong[arm] = wrong

        refine = sum(counter[t] for t in REFINEMENT_TOOLS)
        rel = counter["search_relevance"]
        print(
            f"{arm:<11} refine {refine:>3}/{len(turns)} ({refine / len(turns):5.1%})"
            f"   relevance {rel:>3}"
            f"   floor {floor_score[arm]:5.1%}"
        )

    print("\n=== full distribution ===")
    names = [*TOOL_MENU, "(malformed)", "(unknown)"]
    print(f"{'tool':<20}" + "".join(f"{a:>12}" for a in ARMS))
    for name in names:
        if not any(picks[a][name] for a in ARMS):
            continue
        print(f"{name:<20}" + "".join(f"{picks[a][name]:>12}" for a in ARMS))

    print("\n=== share of refinement picks that went to search_relevance ===")
    for arm in ARMS:
        refine = sum(picks[arm][t] for t in REFINEMENT_TOOLS)
        share = picks[arm]["search_relevance"] / refine if refine else 0.0
        print(f"  {arm:<11} {share:6.1%}  ({picks[arm]['search_relevance']} of {refine})")

    print("\n=== verdict against the criteria fixed before the run ===")
    a_refine = sum(picks["A-shipped"][t] for t in REFINEMENT_TOOLS) / len(turns)
    faithful = a_refine < 0.10
    print(
        f"  0. faithfulness: arm A refines {a_refine:.1%} "
        f"-- {'reproduces the sessions' if faithful else 'DOES NOT match; verdicts below are void'}"
    )

    def rel_share(arm: str) -> float:
        refine = sum(picks[arm][t] for t in REFINEMENT_TOOLS)
        return picks[arm]["search_relevance"] / refine if refine else 0.0

    fired = []
    if rel_share("B-order") > 0.15:
        fired.append("ORDERING")
    if rel_share("C-wording") > 0.15 and rel_share("B-order") <= 0.15:
        fired.append("WORDING")
    d_refine = sum(picks["D-nudge"][t] for t in REFINEMENT_TOOLS) / len(turns)
    if d_refine > 0.20 and a_refine < 0.05:
        fired.append("PROMPT")
    if all(score < 0.70 for score in floor_score.values()):
        fired.append("MODEL")

    print(f"  1. ordering: B relevance share {rel_share('B-order'):.1%} (fires above 15%)")
    print(f"  2. wording:  C relevance share {rel_share('C-wording'):.1%} (fires above 15%)")
    print(f"  3. prompt:   D refines {d_refine:.1%} against A's {a_refine:.1%} (fires above 20%)")
    print(
        f"  4. model:    floor {min(floor_score.values()):.1%}-{max(floor_score.values()):.1%} "
        f"(fires if every arm is under 70%)"
    )
    print(f"\n  FIRED: {', '.join(fired) if fired else 'nothing -- none of the three explains it'}")

    worst = min(floor_score, key=lambda a: floor_score[a])
    if floor_wrong[worst]:
        print(f"\n=== floor mistakes in the weakest arm ({worst}) ===")
        for utterance, tool in floor_wrong[worst]:
            print(f"  {tool:<18} <- {utterance}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
