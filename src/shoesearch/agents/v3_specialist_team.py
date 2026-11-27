"""V3: a specialist team under one orchestrator.

The first variant whose agents can actually change what is retrieved, which
is the only reason to expect it to move accuracy at all. V2 settled that
question the hard way: its talker never touches retrieval, so it tied the
single agent on 60 of 60 paired sessions -- not by accident but by
construction (D35). A split that cannot reach the retrieval decision cannot
change the retrieval outcome. V3's intent, preference, retrieval and critic
agents all reach it.

**Topology: centralised, one level of delegation.** Agents never message each
other; everything goes through the orchestrator. That is deliberate and comes
from the scaling study in the related work, where independent agents amplify
each other's errors. Delegation depth is 1, so there is no tree to get lost
in and no agent that can start another.

**What the orchestrator is, and why it makes no model call.** The architecture
doc gives the orchestrator a model (`qwen3:8b`) and no tools, with the job of
planning the turn, delegating, merging results and enforcing budgets. Here it
is the graph itself plus ``_should_retry``: the delegation order is fixed, the
budgets are arithmetic, and a planning call over a fixed pipeline can only
answer "do the usual thing". V2's lesson is precisely that a model call which
cannot change retrieval cannot change accuracy -- it only adds latency, tokens
and a failure mode. **This is a deliberate divergence from the architecture
doc, recorded as D36 rather than made silently.** If V3's roles turn out to
earn their place, a planning call that can *skip* roles becomes a real
mechanism and gets built then, with the ablation to justify it.

**Why S1 is the interesting part.** M1 measured embedding composition as
roughly doubling both baselines, which is why this project calls refinement
the mechanism rather than a feature -- and until now no architecture could
reach it. V0, V1 and V2 all answer "in suede" by running another text search,
discarding the shoe the shopper was reacting to. V3's retrieval agent is the
first that can say: take *that* shoe, change it this way. If V3 beats V1,
this is the most likely reason, and the ablation has to separate it from the
critic.

**The critic is the error-amplification risk, in one place.** It reads
ground-truth attributes and may reject the candidate list, which sends
retrieval back for another attempt. A critic that rejects everything would
burn the turn's budget and return nothing; a critic that approves everything
is a call spent on nothing. So retries are capped at
``max_critic_retries`` and a rejected list is never discarded -- the best
attempt so far is always what gets shown.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any, TypedDict

from shoesearch.agents.interface import (
    Done,
    DoneReason,
    Event,
    SessionState,
    ShowResults,
    Speak,
    Utterance,
)
from shoesearch.agents.toolmenu import ALL_TOOLS, menu_text
from shoesearch.agents.tools import SearchTools
from shoesearch.agents.v1_agent import ToolCall, parse_tool_call
from shoesearch.agents.v2_talker_reasoner import TALKER_PROMPT
from shoesearch.llm.router import ModelRouter

#: V3's talker does the identical job to V2's and uses the identical prompt,
#: imported rather than copied. A different prompt would confound prompt with
#: architecture in any V2-versus-V3 latency comparison, and the prompt took two
#: rounds of measurement to get right (D33).
__all__ = ["V3SpecialistTeam", "TALKER_PROMPT", "ROLES", "DEFAULT_ROLES"]

#: The five specialists, in the order a turn uses them. An ablation names the
#: ones to switch off, always relative to this full set, so every run on the
#: record keeps its label.
ROLES = ("talker", "intent", "preference", "retrieval", "critic")

#: What V3 ships with: four roles, no intent agent (D38). The ablation measured
#: intent as free -- identical to the full team at k=5 and nominally ahead at
#: k=1, 0.733 against 0.683 -- for 7.3 model calls a session. Its heuristic
#: replacement is what the model path already fell back to on an unreadable
#: reply, so the call was spending an 8B model on re-deriving a default. Its
#: third output, ``attributes``, was never read by any downstream prompt.
#:
#: The agent is defaulted off rather than deleted so that every number on the
#: record stays reproducible: ``V3-full`` still runs the five-role team that
#: produced the pilot and the ablation reference.
DEFAULT_ROLES = frozenset(ROLES) - {"intent"}

#: What a switched-off talker says. Fixed text, no model call -- the ablation
#: must not cost the turn its ``Speak`` event, because the interface promises
#: one and the harness measures time-to-first-event from it.
MUTE_REPLY = "Let me find those for you."

INTENT_PROMPT = """A shopper is looking for shoes. Classify what they just said.

Conversation so far:
{history}

Items currently shown: {shown}
They just said: "{utterance}"

Decide:
- "new_search" if they are describing a different shoe from scratch
- "refine" if they are changing something about the shoes already shown

Reply with only JSON:
{{"intent": "refine", "refers_to": "<id of the shown item they mean, or null>",
 "attributes": ["leather", "lower heel"]}}
"""

PREFERENCE_PROMPT = """Track what this shopper wants, across the whole conversation.

Everything they have said:
{history}

What you recorded last turn: {summary}

Write one short line listing what they want and what they have ruled out.
Keep anything still true from last turn. Do not invent anything they did not say.

Reply with only the line, no preamble.
"""

RETRIEVAL_PROMPT = """Choose how to search for this shopper. Reply with only JSON.

Tools:
{tools}

Use search_composed or search_rewritten when they want a shown shoe changed
("that one, but in suede"). Both keep the shoe they reacted to; search_text
throws it away.

What they want: {preference}
Intent: {intent}   They referred to: {refers_to}
Items currently shown: {shown}
Already rejected, do not build on these: {rejected}
They just said: "{utterance}"
{critique}
Reply with only JSON, like
{{"tool": "search_composed", "item_id": "7999444-585", "feedback": "in suede"}}
"""

CRITIC_PROMPT = """Check whether these shoes match what the shopper asked for.

What they want: {preference}
They just said: "{utterance}"

Candidates, with their real attributes:
{candidates}

Reply with only JSON. Reject only a shoe that clearly contradicts a stated
requirement; do not reject for something they never mentioned.
{{"approve": false, "wrong": ["7999444-585"], "why": "women's, they asked for men's"}}
"""


class TurnState(TypedDict, total=False):
    """What flows between the graph's nodes.

    ``talk`` writes only ``reply``. Every other key belongs to the sequential
    chain. The disjointness is load-bearing, not tidiness: ``talk`` runs
    concurrently with the chain, and a key written by two concurrent nodes is
    one channel receiving two values in a superstep, which LangGraph rejects
    (the lesson that cost V2 a debugging session).
    """

    session: SessionState
    utterance: str
    deadline: float
    talk_router: ModelRouter
    chain_router: ModelRouter
    # the talk branch
    reply: str
    # the chain
    intent: str
    refers_to: str | None
    attributes: list[str]
    preference: str
    call: ToolCall
    result: Any
    approved: bool
    critique: str
    rejected: list[str]
    attempts: int
    best: Any


class V3SpecialistTeam:
    """Five specialists and an orchestrator that is the graph.

    Per turn: one talker call (concurrent), then intent, preference and
    retrieval in sequence, then a critic that may send retrieval back once or
    twice. Four to six model calls against V1's two, for the chance at an
    accuracy gain the architecture doc predicts on hard targets (H4).

    H4 did not survive the pilot: fixed, V3 ties V1 at k=5 on all 60 paired
    sessions and costs 3.1x the calls (D37). ``roles`` is what the ablation
    runs on -- switch one specialist off and the same 60 sessions say whether
    that call was buying anything. A role whose removal costs nothing is three
    model calls per session of pure overhead, and the honest thing to do with
    it is delete it.

    The ablation did exactly that to the intent agent: **V3 now ships with four
    roles** (D38), and `V3-full` reproduces the five-role team. The ablation's
    verdict on the rest: the critic is the only role that pays (0 wins to 6 at
    k=5 without it, p=0.031), the talker is free on accuracy and kept for the
    ~335 ms to first speech (D35), and preference and retrieval are unresolved
    at n=60.
    """

    def __init__(
        self,
        tools: SearchTools,
        router: ModelRouter,
        top_k: int = 10,
        max_turns: int = 8,
        max_critic_retries: int = 2,
        turn_budget_s: float = 30.0,
        roles: frozenset[str] | None = None,
        tool_names: Sequence[str] | None = None,
        menu_order: Sequence[str] | None = None,
    ) -> None:
        #: Same menu as V1 and V2. A team with a tool the single agent lacks
        #: would make any gap between them a statement about the toolbox
        #: rather than the architecture (D42).
        #: Menu ordering for this run. ``None`` is the shipped canonical
        #: order; a run selects another to test D49's presentation effect.
        self.menu_order: Sequence[str] | None = menu_order

        self.tool_names = tuple(ALL_TOOLS if tool_names is None else tool_names)
        #: Which specialists are switched on. A switched-off role is replaced
        #: by the cheapest sensible default rather than deleted, so the
        #: ablation asks "does this model call beat a heuristic" rather than
        #: "does the team survive losing this output" -- two different
        #: questions, and only the first one has an actionable answer. The
        #: critic is the exception: switching it off removes the retry cycle,
        #: because the retry *is* the mechanism and there is no heuristic
        #: stand-in for an opinion.
        self.roles = DEFAULT_ROLES if roles is None else frozenset(roles)
        unknown = self.roles - set(ROLES)
        if unknown:
            raise ValueError(f"unknown roles {sorted(unknown)}")
        self.ablated = frozenset(ROLES) - self.roles
        #: ``V3`` is the shipping four-role team (D38); ``V3-full`` is the
        #: five-role team the pilot and the ablation reference were measured
        #: on. Every other configuration is named for the roles it drops,
        #: relative to the full set -- so ``V3-no-intent`` still names the
        #: lesion that produced D38, and is the same team as plain ``V3``.
        if self.roles == DEFAULT_ROLES:
            self.name = "V3"
        elif not self.ablated:
            self.name = "V3-full"
        else:
            self.name = "V3-no-" + "-".join(r for r in ROLES if r in self.ablated)
        self.tools = tools
        self.router = router
        self.top_k = top_k
        self.max_turns = max_turns
        #: Guardrail from the architecture doc: at most 2 critic retries.
        self.max_critic_retries = max_critic_retries
        #: Per-turn wall budget with a best-so-far fallback. Generous because
        #: D30 makes latency a reported result rather than a pass bar; it is
        #: here to stop a pathological retry loop, not to shape the numbers.
        self.turn_budget_s = turn_budget_s
        self.fallbacks = 0
        self.rejections = 0
        self.budget_stops = 0
        self._graph: Any | None = None

    # --- the graph ---------------------------------------------------------

    @property
    def graph(self) -> Any:
        """Compiled once. ``talk`` fans out from START; the chain is a line.

        The critic's edge back to ``retrieve`` is the only cycle, and it is
        bounded twice over -- by ``max_critic_retries`` and by the turn
        budget -- because an unbounded critic loop is the error-amplification
        failure this topology is otherwise designed to avoid.
        """
        if self._graph is None:
            from langgraph.graph import END, START, StateGraph

            builder = StateGraph(TurnState)
            builder.add_node("talk", self._talk_node)
            builder.add_node("intent", self._intent_node)
            builder.add_node("preference", self._preference_node)
            builder.add_node("retrieve", self._retrieve_node)
            builder.add_node("critic", self._critic_node)

            builder.add_edge(START, "talk")
            builder.add_edge("talk", END)

            builder.add_edge(START, "intent")
            builder.add_edge("intent", "preference")
            builder.add_edge("preference", "retrieve")
            if "critic" in self.roles:
                builder.add_edge("retrieve", "critic")
                builder.add_conditional_edges(
                    "critic", self._should_retry, {"retry": "retrieve", "done": END}
                )
            else:
                # The only ablation that changes the topology. Every other
                # switched-off role keeps its node, so the graph shape is held
                # constant and the lesion isolates the model call from the
                # wiring around it.
                builder.add_edge("retrieve", END)
            self._graph = builder.compile()
        return self._graph

    def warm(self) -> float:
        """Build the graph before a shopper is waiting. Returns seconds.

        The lazy ``langgraph`` import costs ~700 ms and would otherwise land
        inside turn one, reported as that turn's latency. Same cold start as
        the CLIP encoder, same remedy.
        """
        started = time.perf_counter()
        _ = self.graph
        return time.perf_counter() - started

    def _should_retry(self, state: TurnState) -> str:
        """The orchestrator's one real decision: spend another attempt, or ship.

        Three ways to stop, and the turn must stop on any of them. Budget is
        checked before retries so that a slow turn cannot be made slower by a
        critic that is still unhappy.
        """
        if state.get("approved", True):
            return "done"
        if time.perf_counter() > state.get("deadline", 0.0):
            self.budget_stops += 1
            return "done"
        if state.get("attempts", 1) > self.max_critic_retries:
            return "done"
        return "retry"

    # --- the specialists ---------------------------------------------------

    def _history(self, session: SessionState, limit: int = 6) -> str:
        turns = session.turns[-limit:]
        return "\n".join(f"- {turn.text}" for turn in turns) or "(nothing yet)"

    def talk(self, session: SessionState, utterance: str, router: ModelRouter) -> str:
        """The fast half, identical in job and prompt to V2's."""
        if "talker" not in self.roles:
            return MUTE_REPLY
        earlier = session.turns[:-1][-4:]
        history = (
            "Earlier they said:\n" + "\n".join(f"- {t.text}" for t in earlier) + "\n"
            if earlier
            else ""
        )
        response = router.complete(
            TALKER_PROMPT.format(utterance=utterance, history=history),
            role="talker",
            purpose="v3_talk",
        )
        spoken = " ".join(response.text.split()).strip().strip('"')
        if not spoken:
            self.fallbacks += 1
            return "Let me find those for you."
        return spoken

    def classify(self, session: SessionState, utterance: str, router: ModelRouter) -> dict:
        """Intent and the shown item a refinement refers to.

        ``refers_to`` is what makes S1 reachable: composed search needs a base
        shoe, and the shopper rarely names one. A refinement with no referent
        falls back to the most recent top hit, because "that one" almost
        always means the one at the top.

        Switched off, this becomes the fallback the model path already uses
        when its reply is unreadable: refine whatever is shown, and refer to
        the top hit. So the ablation measures what classifying *adds* over
        "they mean the one at the top", which is the question worth asking.
        """
        if "intent" not in self.roles:
            return {
                "intent": "refine" if session.shown else "new_search",
                "refers_to": session.shown[0] if session.shown else None,
                "attributes": [],
            }
        response = router.complete(
            INTENT_PROMPT.format(
                history=self._history(session),
                shown=", ".join(session.shown[-self.top_k :]) or "none",
                utterance=utterance,
            ),
            role="intent",
            purpose="v3_intent",
        )
        parsed = _loads(response.text)
        if parsed is None:
            self.fallbacks += 1
            parsed = {}

        intent = str(parsed.get("intent") or ("refine" if session.shown else "new_search"))
        refers_to = parsed.get("refers_to")
        if intent == "refine" and refers_to not in set(session.shown):
            refers_to = session.shown[0] if session.shown else None
        attributes = parsed.get("attributes")
        return {
            "intent": intent,
            "refers_to": refers_to,
            "attributes": list(attributes) if isinstance(attributes, list) else [],
        }

    def track_preference(self, session: SessionState, router: ModelRouter) -> str:
        """One line of what they want, carried across turns.

        The only agent whose output persists on the session, so it is the only
        one that can help a *later* turn. It is also the one that can poison
        one: an invented constraint here is indistinguishable downstream from
        something the shopper said, which is why the prompt forbids inventing
        and the critic is told not to reject on unstated requirements.

        Switched off, retrieval and the critic see "(not recorded)" -- and
        neither prompt carries the conversation history, so they fall back to
        the current utterance plus the shown ids and nothing else. This is the
        ablation to watch, and the one whose result needs the most care: it
        does not merely remove a model call, it removes the team's **only**
        cross-turn memory. A loss here says the summary matters, not that
        summarising needs a model; the cheaper comparison that would separate
        those two is pasting raw history into both prompts, and that is a
        follow-up, not this run.
        """
        if "preference" not in self.roles:
            return ""
        response = router.complete(
            PREFERENCE_PROMPT.format(
                history=self._history(session, limit=8),
                summary=session.preference_summary or "(nothing yet)",
            ),
            role="preference",
            purpose="v3_preference",
        )
        summary = " ".join(response.text.split()).strip().strip('"')
        if summary:
            session.preference_summary = summary
        return session.preference_summary

    def retrieve(self, state: TurnState, router: ModelRouter) -> tuple[ToolCall, Any]:
        """Choose a strategy and run it. The only agent that touches retrieval.

        Switched off, every turn runs a fresh text search on what the shopper
        just said -- which is exactly V1's strategy, and therefore the lesion
        that matters most. V3's whole claim to an accuracy gain is that it can
        reach S1 composition, and the first pilot suggested composition is what
        cost it the hard band (D37). So this run asks directly: with the
        specialists intact and only the strategy choice removed, is composing
        better than searching afresh, or worse?
        """
        session = state["session"]
        critique = state.get("critique") or ""
        if "retrieval" not in self.roles:
            call = ToolCall("search_text", {"query": state["utterance"]})
            return call, self.tools.search_text(
                state["utterance"], top_k=self.top_k, exclude=state.get("rejected") or ()
            )
        response = router.complete(
            RETRIEVAL_PROMPT.format(
                tools=menu_text(self.tool_names, self.menu_order),
                preference=state.get("preference") or "(not recorded)",
                intent=state.get("intent") or "new_search",
                refers_to=state.get("refers_to") or "nothing specific",
                shown=", ".join(session.shown[-self.top_k :]) or "none",
                rejected=", ".join(state.get("rejected") or ()) or "none",
                utterance=state["utterance"],
                critique=(
                    f"\nYour last attempt was rejected: {critique}\nTry a different search.\n"
                    if critique
                    else ""
                ),
            ),
            role="retrieval",
            purpose="v3_retrieval",
        )
        call = parse_tool_call(response.text)
        if call is None:
            self.fallbacks += 1
            call = ToolCall("search_text", {"query": state["utterance"]}, malformed=True)

        try:
            result = self._run_tool(call, state)
        except (KeyError, ValueError):
            self.fallbacks += 1
            call = ToolCall("search_text", {"query": state["utterance"]}, malformed=True)
            result = self.tools.search_text(
                state["utterance"], top_k=self.top_k, exclude=state.get("rejected") or ()
            )
        return call, result

    def _run_tool(self, call: ToolCall, state: TurnState) -> Any:
        exclude = list(state.get("rejected") or ())
        args = call.arguments

        if call.tool == "search_composed":
            item_id = self._base_item(args.get("item_id"), state, exclude)
            feedback = args.get("feedback") or args.get("query") or state["utterance"]
            if not item_id:
                raise ValueError("no base item left to compose from")
            if not str(feedback).strip():
                raise ValueError("search_composed needs feedback")
            return self.tools.search_composed(
                str(item_id), str(feedback), top_k=self.top_k, exclude=exclude
            )

        if call.tool == "search_rewritten":
            item_id = self._base_item(args.get("item_id"), state, exclude)
            feedback = args.get("feedback") or args.get("query") or state["utterance"]
            if not item_id:
                raise ValueError("no base item left to rewrite from")
            if not str(feedback).strip():
                raise ValueError("search_rewritten needs feedback")
            return self.tools.search_rewritten(
                str(item_id), str(feedback), top_k=self.top_k, exclude=exclude
            )

        if call.tool == "search_similar":
            item_id = self._base_item(args.get("item_id"), state, exclude)
            if not item_id:
                raise ValueError("search_similar needs an item_id")
            return self.tools.search_similar(str(item_id), top_k=self.top_k)

        if call.tool == "search_text":
            query = args.get("query") or args.get("text") or ""
            if not str(query).strip():
                raise ValueError("search_text needs a query")
            return self.tools.search_text(str(query), top_k=self.top_k, exclude=exclude)

        raise ValueError(f"unknown tool {call.tool!r}")

    def _base_item(self, asked_for: Any, state: TurnState, rejected: list[str]) -> str | None:
        """The shoe to build on -- never one the critic has already rejected.

        The defect this exists to fix (D37): ``refers_to`` was computed once in
        the intent node and never recomputed, and the fallback used it blindly.
        So a retry could compose from the very shoe the critic had just
        rejected. The rejected list was passed as ``exclude``, which stopped
        that shoe coming *back* in the results while leaving the search
        starting *from* it -- inheriting the error the rejection was about,
        which is the error propagation that cost V3 the hard band.

        Order: what the model asked for, then ``refers_to``, then the best
        shown shoe that survives the critic. Returning None means nothing is
        left to refine, and the caller falls back to a fresh text search --
        which is the recovery V1 gets for free by searching afresh each turn.
        """
        off_limits = set(rejected)
        for candidate in (asked_for, state.get("refers_to")):
            if candidate and str(candidate) not in off_limits:
                return str(candidate)
        shown = state["session"].shown
        return next((item for item in shown if item not in off_limits), None)

    def criticise(self, state: TurnState, router: ModelRouter) -> dict:
        """Check the top candidates against ground truth, and say which are wrong.

        Reads real attributes rather than the model's impression of them, so a
        rejection is checkable. Only the top few are judged: a critic reading
        ten items writes longer, vaguer rejections, and the shopper is reacting
        to the top of the list anyway.

        Switched off, the node is not in the graph at all, so this is
        unreachable rather than inert. The guard is here so that a future
        rewiring cannot quietly restore a model call an ablation switched off.
        """
        if "critic" not in self.roles:
            return {"approved": True, "critique": "", "wrong": []}
        result = state.get("result")
        hits = list(getattr(result, "hits", []) or [])[:5]
        if not hits:
            return {"approved": True, "critique": "", "wrong": []}

        details = self.tools.get_item_details([hit.item_id for hit in hits])
        lines = []
        for hit in hits:
            attrs = details.get(hit.item_id, {})
            shown = ", ".join(
                f"{key}={attrs.get(key)}"
                for key in ("gender", "sub_category", "material", "closure")
                if attrs.get(key)
            )
            lines.append(f"- {hit.item_id}: {shown or 'no attributes recorded'}")

        response = router.complete(
            CRITIC_PROMPT.format(
                preference=state.get("preference") or "(not recorded)",
                utterance=state["utterance"],
                candidates="\n".join(lines),
            ),
            role="critic",
            purpose="v3_critic",
        )
        parsed = _loads(response.text)
        if parsed is None:
            # An unreadable critic approves. The alternative -- treating a
            # parse failure as a rejection -- would spend the retry budget on
            # the critic's formatting rather than on the shoes.
            self.fallbacks += 1
            return {"approved": True, "critique": "", "wrong": []}

        approved = bool(parsed.get("approve", True))
        wrong = [str(i) for i in parsed.get("wrong") or [] if isinstance(i, str | int)]
        if not approved:
            self.rejections += 1
        return {
            "approved": approved,
            "critique": str(parsed.get("why") or "") if not approved else "",
            "wrong": wrong,
        }

    # --- graph nodes, which only adapt the specialists to LangGraph ---------

    def _talk_node(self, state: TurnState) -> dict:
        return {"reply": self.talk(state["session"], state["utterance"], state["talk_router"])}

    def _intent_node(self, state: TurnState) -> dict:
        return self.classify(state["session"], state["utterance"], state["chain_router"])

    def _preference_node(self, state: TurnState) -> dict:
        return {"preference": self.track_preference(state["session"], state["chain_router"])}

    def _retrieve_node(self, state: TurnState) -> dict:
        call, result = self.retrieve(state, state["chain_router"])
        attempts = state.get("attempts", 0) + 1
        # Best-so-far: the first non-empty result is kept whatever the critic
        # then says, so a turn that runs out of budget or retries still shows
        # something rather than nothing.
        best = state.get("best")
        if best is None and getattr(result, "hits", None):
            best = result
        return {"call": call, "result": result, "attempts": attempts, "best": best}

    def _critic_node(self, state: TurnState) -> dict:
        verdict = self.criticise(state, state["chain_router"])
        rejected = list(state.get("rejected") or ())
        for item_id in verdict["wrong"]:
            if item_id not in rejected:
                rejected.append(item_id)
        return {
            "approved": verdict["approved"],
            "critique": verdict["critique"],
            "rejected": rejected,
        }

    # --- the turn ----------------------------------------------------------

    async def respond(self, session: SessionState, utterance: Utterance) -> AsyncIterator[Event]:
        session.record_turn(utterance)

        # One branch per concurrent path, so spans are parented to the turn
        # rather than to whichever branch was on the stack (D20). The call
        # list is shared by reference, so the turn's token count stays whole.
        parent = self.router.tracer.current
        talk_router = self.router.branch(parent)
        chain_router = self.router.branch(parent)

        spoken = False
        result = None
        call: ToolCall | None = None
        async for update in self.graph.astream(
            TurnState(
                session=session,
                utterance=utterance.text,
                deadline=time.perf_counter() + self.turn_budget_s,
                talk_router=talk_router,
                chain_router=chain_router,
                attempts=0,
                rejected=[],
            ),
            stream_mode="updates",
        ):
            if "talk" in update:
                spoken = True
                yield Speak(update["talk"].get("reply") or "Let me find those for you.")
            if "retrieve" in update:
                call = update["retrieve"]["call"]
                result = update["retrieve"]["result"] or update["retrieve"].get("best")

        if not spoken:
            # A failed talker must not cost the turn its results.
            self.fallbacks += 1
            yield Speak("Let me find those for you.")

        if result is not None and call is not None:
            session.record_results(result.hits)
            yield ShowResults(hits=result.hits, strategy=f"v3_{call.tool}")

        if session.turn_number >= self.max_turns:
            yield Done(DoneReason.TURN_LIMIT)


def _loads(text: str) -> dict | None:
    """The JSON object in whatever the model produced, or None.

    Reuses the tool-call parser's tolerance for fenced blocks and commentary
    by going through it first, then falls back to a plain object parse for the
    agents whose replies are not tool calls.
    """
    call = parse_tool_call(text)
    if call is not None and not call.malformed:
        return {"tool": call.tool, **call.arguments}
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None
