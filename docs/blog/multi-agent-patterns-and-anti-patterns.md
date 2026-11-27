# Four papers disagree about multi-agent systems. Here is what survives reading them properly.

I am building a voice-driven shoe-search assistant as an experiment platform. The point is
not the shoes. The point is to compare a conventional NLU pipeline, a single agent with
tools, and several multi-agent architectures on the same task, with the same retrieval, the
same evaluation harness and the same hardware — and find out which of them is actually
worth the money.

Before building the multi-agent variants, I read the four sources most often cited for and
against them. They appear to contradict each other. One tells you to keep it simple, one
tells you flatly not to do it, one catalogues fourteen ways it breaks, and one reports an
81% improvement. Read carefully, they agree more than they look like they do — and the
disagreement that remains is the useful part.

I also found that the most-quoted numbers from the most recent of them are wrong in
circulation — eight of them, when I checked against the paper. Then I turned the same
scepticism on my own evaluation harness and found eleven more faults there, each of which
would have produced a confident and wrong answer about whether agents help. Those two
sections turned out to be the most practical thing here, so they get their own headings.

---

## 1. Most things called "multi-agent" are workflows

Anthropic's [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents)
(Erik S. and Barry Zhang, December 2024) draws the distinction everything else depends on.
**Workflows** are "systems where LLMs and tools are orchestrated through predefined code
paths." **Agents** are systems where the model directs its own process, "maintaining control
over how they accomplish tasks."

The post names five patterns, and it is worth noticing that four of them are workflows:

| Pattern | What it is | When |
|---|---|---|
| Prompt chaining | Each call processes the last one's output, with optional programmatic gates | The task decomposes cleanly into fixed subtasks |
| Routing | Classify the input, send it to a specialised follow-up | Distinct categories handled better separately |
| Parallelisation | *Sectioning* splits independent subtasks; *voting* runs the same one repeatedly | Speed, or multiple attempts for confidence |
| Orchestrator-workers | A central model decomposes, delegates, synthesises | **Subtasks cannot be predicted in advance** |
| Evaluator-optimiser | One model generates, another critiques, in a loop | Clear evaluation criteria and iteration demonstrably helps |

Only the last row of the taxonomy — "agents" proper — hands control to the model.

This matters because the orchestrator-workers pattern is what most people mean when they say
they are building a multi-agent system, and its distinguishing feature is precise: subtasks
"aren't pre-defined, but determined by the orchestrator." If you know the subtasks at design
time, you do not have an agent problem. You have a workflow, and a workflow is predictable,
cheaper and easier to debug.

The post's own advice is unambiguous: "we recommend finding the simplest solution possible,
and only increasing complexity when needed," and, with the emphasis in the original, "you
should consider adding complexity _only_ when it demonstrably improves outcomes."

Two caveats worth carrying. The page now carries a note that the tooling landscape has
changed since it was written, so treat it as a dated post about patterns rather than tools.
And — this surprised me — **it never uses the phrase "multi-agent" at all.** It is cited
constantly in multi-agent arguments, and it is not about them. It gives you the vocabulary,
not the verdict.

---

## 2. The case against, and it is narrower than its title

Cognition's [Don't Build Multi-Agents](https://cognition.com/blog/dont-build-multi-agents)
(Walden Yan, June 2025) is the strongest statement of the opposing view: "in 2025, running
multiple agents in collaboration only results in fragile systems."

The argument rests on two principles, stated as such:

> **Principle 1:** Share context, and share full agent traces, not just individual messages.
>
> **Principle 2:** Actions carry implicit decisions, and conflicting decisions carry bad
> results.

The example is a Flappy Bird clone, split into two subtasks: build the scrolling background
with pipes, and build the bird. The first subagent builds a background that looks like Super
Mario Bros. The second builds a bird that does not move like the Flappy Bird bird. The final
agent is left combining two misunderstandings.

The obvious fix — copy the original task into every subagent — gets addressed directly. Real
conversations are multi-turn, the parent may have made tool calls while decomposing, and any
of that can change what the task means. Hence Principle 1.

So the post tries a second version where each agent sees the previous agents' full context.
It is *still* wrong: the bird and the background come out in different visual styles, because
the subagents acted on "conflicting assumptions not prescribed upfront." Hence Principle 2.
This second iteration is the part people skip when they cite the post, and it is the real
argument. Sharing context is not sufficient. The failure is not informational, it is that two
agents each made a reasonable decision and the decisions disagreed.

What it recommends instead: a "single-threaded linear agent" where context is continuous,
and for tasks too long for that, a dedicated model that compresses the history into key
details, events and decisions. It concedes that this is "hard to get right," that Cognition
fine-tuned a smaller model for it, and that it still hits a limit.

**It also concedes more than its title suggests.** It calls Claude Code's subagents a
sanctioned pattern — because, as of mid-2025, they never ran in parallel with the main agent
and were usually confined to answering a well-defined question rather than writing code. The
benefit named is that the subagent's investigative work stays out of the main agent's
history. That is a real multi-agent design, endorsed in a post called *Don't Build
Multi-Agents*, and the thing that makes it acceptable is that **no two agents are making
decisions that have to agree**.

The author's own framing of the principles is "so rarely worth violating that you should by
default rule out any agent architectures that don't abide by them." By default. He also says
"our theories are likely not perfect."

---

## 3. Fourteen ways it breaks, counted

The strongest empirical source is
[Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) (Cemri et al., UC
Berkeley; I read v3, October 2025). The authors hand-annotated 1,642 execution traces across
seven open-source multi-agent frameworks, developing the taxonomy from a 150-trace set with
six expert annotators and reporting Cohen's κ = 0.88 in the final agreement rounds. The
systems they studied failed between 41% and 86.7% of the time.

The result is MAST, fourteen failure modes in three categories:

**System design issues** — disobey task specification (11.8%), disobey role specification
(1.5%), step repetition (15.7%), loss of conversation history (2.8%), unaware of termination
conditions (12.4%).

**Inter-agent misalignment** — conversation reset (2.2%), fail to ask for clarification
(6.8%), task derailment (7.4%), information withholding (0.85%), ignored other agent's input
(1.9%), reasoning-action mismatch (13.2%).

**Task verification** — premature termination (6.2%), no or incomplete verification (8.2%),
incorrect verification (9.1%).

Those percentages are the paper's, per failure mode. The paper does not state the denominator
in the text; they sum to roughly 100%, which suggests shares of all failure labels rather
than shares of traces, so I would not write "X% of traces" without checking the figure
yourself.

Three things stand out.

**The most common failure is step repetition**, at 15.7% — an agent redoing work that was
already done. Then reasoning-action mismatch at 13.2%, where an agent's actions don't follow
from its own stated reasoning. Neither is exotic. Both are the kind of thing that looks like
a prompt problem and isn't.

**A whole category is about agents talking to each other**, and on my arithmetic from the
per-mode numbers it is about a third of all failure labels. That category does not exist in a
single-agent system. It is the cost of the architecture itself, not of the task.

**Better prompts help, but only somewhat.** The authors improved ChatDev by +9.4% with role
and workflow fixes, and by +15.6% with an added high-level verification step. Their own
conclusion on that: "Although first step interventions lead to performance gains, not all
failure modes are resolved, and task completion rates still remain low." And more pointedly:
"we conjecture that improvements in the base model capabilities will be insufficient to
address the full MAST."

That last sentence is the one to sit with. The claim is not that today's models are too weak.
It is that waiting for better models will not fix this class of problem, because the problem
is organisational.

The authors are careful: "we do not claim MAST is exhaustive." Their own epigraph, after
Tolstoy, is better than anything I could write here: *"Successful systems all work alike; each
failing system has its own problems."*

---

## 4. When it does work, and what actually predicts it

The most recent source is Google's
[Towards a Science of Scaling Agent Systems](https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/)
(Kim et al., arXiv 2512.08296 — a Google Research, Google DeepMind and MIT collaboration).
It evaluates **260 configurations**: five architectures (single-agent plus independent,
decentralised, centralised and hybrid multi-agent), six benchmarks, nine models across
OpenAI, Google and Anthropic.

The headline result is a genuine split. On **Finance Agent**, a task that decomposes into
parallel information streams, the centralised architecture scored **+80.8%** over the single
agent (0.631 against 0.349). On **PlanCraft**, a sequential planning task, *every* multi-agent
variant was worse: **−39.1%** for hybrid down to **−70.0%** for independent.

The paper's explanation is the single most useful sentence I read in this whole exercise:

> "sequential interdependence, rather than complexity alone, determines coordination
> viability."

Complexity is not the criterion. Hard tasks do not call for more agents. **Separable** tasks
do. If step two needs the output of step one, splitting it across agents buys you coordination
overhead and nothing else — and the paper's trace analysis shows exactly that, with
centralised teams on PlanCraft inventing redundant subtasks like "research recipe" for a
lookup that was instantaneous.

Two mechanisms are worth knowing:

**The capability ceiling.** The paper's most robust finding, surviving cluster-robust
inference and Holm–Bonferroni correction (p = 0.004), is that coordination yields diminishing
returns once the single-agent baseline is above roughly 45%. The better your single agent
already is, the less a team adds. That is a direct instruction: measure the single agent
first.

**The turn tax.** Turn count follows a power law in the number of agents, T = 2.72 ×
(n+0.5)^1.724, with R² = 0.974. The hybrid architecture takes **6.2× the turns** of a single
agent — 44.3 against 7.2. Whatever accuracy you buy, you pay for it in latency and tokens on
that scale.

And the conclusion that should be on a poster:

> "architecture-task alignment, not number of agents, determines collaborative success."

---

## 5. The numbers everyone quotes from that paper are wrong

I went to the primary sources for all four of these because the project I am doing this for
has a rule about verifying rather than assuming. On the Google paper that rule paid for
itself, and I think the result is more useful than the summary above.

Here is what is circulating versus what the paper says:

| Circulating | Actually |
|---|---|
| 180 configurations | **260.** The 180 is a four-benchmark subset with full cost tracking |
| Four benchmarks | **Six** |
| "+81% on Finance-Agent" | **+80.8%**, and that is the *centralised* architecture specifically |
| "−70% on PlanCraft" | That is the **independent** architecture, the worst one. The multi-agent range is −39.1% to −70.0% |
| Gemini-2.0 Flash peaks at 3 agents | **Not in the paper.** The paper says Flash shows "a clear optimum at 7 agents" |
| Gemini-2.5 Pro scales to 5 | Misreads a *diminishing returns beyond 5* statement. The paper gives **no numeric optimum for Pro** |
| "87% accuracy on unseen tasks" | 87% **architecture-selection** accuracy on held-out *configurations* — against 20% random and 54% capability-only. Not performance prediction, not unseen tasks |
| R² = 0.513 | **Not in the paper.** It reports cross-validated R² of 0.373 and 0.413 |
| A Google Research study | Google Research, **Google DeepMind and MIT** |

Note the shape of the common error. The headline "+81% versus −70%" quietly compares the
*best* architecture on one benchmark against the *worst* architecture on another. Both numbers
are real. Putting them side by side exaggerates the effect, and the paper itself gives the
PlanCraft range as −39.1% to −70.0%.

A caution on agent counts even from the primary source: the 7-agent optimum comes from a sweep
over n ∈ {1, 3, 5, 7, 9} on two Gemini models only, which the authors describe as a
"preliminary exploration." Seven is the best of three tested points above 3, not a located
optimum. And Section 4.4 of the same paper says per-agent reasoning becomes "prohibitively
thin beyond 3–4 agents" under fixed budgets, which sits in open tension with the Flash result.
The paper does not reconcile them. The caption's own hedge is the safe thing to quote: "the
optimal number of agents depends on both model capacity and coordination strategy."

There is no universal optimal N, and anyone who tells you there is has read a summary.

---

## 6. Your own numbers are not safer than theirs

Checking somebody else's statistics is the easy half. The harder half arrived when I built
the rig to produce my own, and it is the part of this post I would most like someone to take
away.

Every source above compares architectures. None of them can tell you whether *your*
comparison is sound. Mine was not, eleven times in one milestone, and each fault would have
produced a confident, publishable, wrong answer about whether agents help. One of them did:
I published the wrong answer to myself and had to withdraw it a day later. One of them is in
this post, and I have left the correction visible rather than quietly editing the number.
Here are the ones that generalise.

**The measurement apparatus was billed to the thing being measured.** My simulated shopper is
an LLM; it takes about a second to decide what to say next. That second happens inside the
session but between the turns, so the tracer had no model call or tool call to attribute it
to and filed it under orchestration overhead. The conventional pipeline — which makes **no
model call at all** — was reported as spending **8.8 seconds per session on orchestration**,
against 392 ms of real work. Latency attribution is the entire point of the comparison, and
it was off by a factor of twenty-two on the baseline.

**Difficulty was anti-correlated with the metric.** I banded target shoes by how crowded their
neighbourhood was, which is the right difficulty for "find this exact shoe". The metric I
actually report asks whether *any* matching shoe appeared — and for that, a crowded
neighbourhood is **easier**, because more shoes match. So the pipeline scored 1.000 on "hard"
targets and 0.611 on "easy" ones. The hypothesis I most want to test is "does the team help
more on hard cases", and I had the labels backwards.

**The simulated shopper flattered the baseline.** My first shopper was scripted, and a script
can only say things the catalogue has words for — "in suede", "with a zipper". That is exactly
what a keyword-matching pipeline is good at. Swapping in a model from a different family
produced "something a bit more formal", "a bit of a block heel", "not too chunky" — and the
measured gap between architectures changed. If your simulated user speaks the baseline's
language, you have measured the simulator.

**Repeating a run three times is not three runs if decoding is greedy.** The protocol says
three runs per target. At temperature zero, with the same prompt, those three are
byte-identical, the spread across them is zero, and every confidence interval collapses to a
point. I nearly shipped intervals of width zero and called it precision.

**The simulated user stopped pursuing the thing it was given.** This is the one I would warn
hardest about, because it is the only fault on this list that makes every dashboard metric
*improve*. Hunting for a lighter simulated shopper, I tried a well-regarded 7B model. On
everything cheap to measure it beat the 11B model it was meant to replace: no unparseable
replies, no false acceptances, a third of the latency, and — unlike the previous candidate,
which shopped for Air Max and Stan Smiths — it invented no products whatsoever. Every
sentence it spoke was grounded in real attributes.

Then I read the transcripts. In **40% of turns it asked for a feature its own hidden target
did not have**, against 2.1% for the model it was replacing. All four probe sessions
converged on asking for a zipper regardless of what they had been given, including one whose
target was a *pull-on* boot: "I think I might need something with a zipper instead."

Think about what that does. The ground truth is the target; the metric asks whether the
system found something matching it. A simulated user that drifts off its target is marking
the system wrong for returning exactly the shoe it was asked for. The success rate falls, the
architecture looks worse, and nothing in the aggregates even hints at why — parse rate,
false-accept rate, latency and token cost all moved the *right* way. Hallucinating a brand is
loud and self-reporting: the session abandons, the number goes to zero, you investigate.
Hallucinating a *constraint* is silent, and it corrupts the ground truth rather than the
measurement, which no amount of instrumentation will catch. If your evaluation depends on a
model playing a user, read what it actually said, every time you change the model.

**Declaring a bar is not enforcing one.** Choosing a small model for one role, I wrote three
pass criteria into the experiment before running it — a latency ceiling, zero invented
specifics, and one sentence per reply — and then implemented two. A candidate duly passed
while repeating itself verbatim in every single reply. The printout had been showing me that
for two runs. An unenforced criterion is a comment.

**And the harness can be reading the wrong text entirely.** The same experiment scored one
candidate at 62 seconds, two fabrications and six over-long replies. All of it was mine: that
model reasons before answering, its prompt template opens the reasoning block, so the reply
came back carrying only a *closing* tag — and my stripper matched an opening tag or a matched
pair, never a close without an open. I had been scoring the model's private deliberation as
its public answer. With the bug fixed it was the best-behaved candidate of the three, and
still disqualified for being slow. Two opposite conclusions from one run, and the difference
was six lines of regex in the apparatus.

**Knowing a failure mode does not protect you from it.** This one is recent enough that I am
still annoyed about it. My simulated shopper is an 11B model; it sits in memory beside the
system it is measuring. Weeks ago I measured that its mere *residency* collapses the thing my
talker-reasoner variant exists to provide — speaking to the shopper before the results
arrive — and I wrote that down as a known effect of the apparatus. Note that this is a
different fault from the first one on this list: there the harness *attributed* its own time
to the system, here it physically starves it.

Then I ran that variant's first full pilot. Across 421 turns the gap between speaking and
showing was a median of **1 ms** — the architecture's entire reason to exist, absent. I
checked whether the fan-out was actually running concurrently, and it was: **1.75×**
measured, model work genuinely overlapping. So I concluded that the architecture cannot win
on this hardware, because two models sharing one GPU each get a slice of it, and the speed-up
the second agent provides is eaten by the contention the second agent creates. A hardware
result wearing an architecture result's clothes. I wrote it up, with numbers, and committed
it.

The control took twenty minutes: the same 60 sessions with a scripted shopper, which loads no
model at all. **334.9 ms**, on 177 of 177 turns, with concurrency unchanged at 1.71×. The
fan-out had been fine the whole time. The apparatus was the entire effect — exactly as I had
already documented, in my own notes, about this exact metric.

Two things made that stick, and both generalise. The control was already on my list of next
steps, and I wrote the conclusion before running it rather than after. And the wrong
conclusion came with a measured ratio attached, which made it *feel* checked: a number beside
a claim is not a check of that claim, but it reads like one, and it reads like one to the
person who put the number there.

There is one more, and it is the one that worries me most, because it is not in the harness
at all. The baseline had a real defect, and I only found it because the simulated shopper started
talking like a person. Told "I'm looking for men's shoes, **not** women's", the pipeline
extracted *women's* — the precise opposite of the request. It had no notion of polarity at
all, and because its slots hold one value each, the rejected word did not add noise, it
**overwrote** the request.

That was **14.6% of turns**, and in two thirds of those a rejected value had replaced a
wanted one. Every source above assumes you are comparing against a competent baseline. A
broken baseline makes every agent you build look good, and the failure is silent: the run
completes, the numbers are plausible, and the conclusion is wrong in the direction you were
hoping for. Fixing it moved the baseline up and cut the agent's measured advantage by about
a fifth — so a fifth of my headline number was never about the agent at all. This has
happened to me once before on this project: an earlier baseline bug, once fixed, improved its
score by **5.8×**, and everything measured against it until then was worthless.

Three more arrived after I first drafted this section, and they are the three I would now
lead with, because each breaks a different assumption the earlier eight all shared.

**A control that could not fail.** An earlier draft of section 8 reported that my
talker-reasoner variant tied the single agent on 60 of 60 sessions — 0 wins, 0 losses,
identical result sequences — and I presented that exact tie as evidence the apparatus was
sound. It was not
evidence of anything. Both architectures were choosing from a menu of **two** tools, and with
two tools there is almost nothing to choose; the tie was a property of the menu, not of the
architectures. When I later gave every variant the same four tools, so that the comparison
was about architecture rather than toolbox, the two disagreed on three of the sixty. A
control that cannot fail is not a control, and the way this one presented itself — a perfect,
suspiciously clean tie — was precisely what made it persuasive. Section 8 carries the
correction in place rather than a silent edit, because deleting the claim would remove the
only evidence that I made the mistake.

**The instrument was right and the product was wrong.** Ten faults in, every one had made the
*measurement* wrong while the system worked. This one ran the other way. The live app built
its architecture through one code path and the evaluation harness built it through another,
and only the harness wired up one of the retrieval strategies. So a turn that chose that
strategy scored fine under evaluation and returned a 500 in the browser. Nothing in any
metric could have shown this, because the metrics were right — the thing being measured and
the thing being shipped had quietly stopped being the same system. If you build an
evaluation rig and a product, write down which code path constructs the thing under test, and
make sure it is one path.

**The metric could not see the phenomenon.** I compared four retrieval strategies on how well
they satisfied a spoken request, and the request that interested me most was negative — "not
pull-on, I want a zip". The metric asked whether the returned shoe had what was wanted. It
never asked whether the shoe *still had what was rejected*, and in this catalogue a single
shoe can list both. So four strategies had been ranked on a measure structurally incapable of
seeing the thing they differed on. Adding the absence requirement changed the ranking
immediately: a strategy that had looked identical to the baseline separated from it. The
general form is worth stating plainly, because it is not a bug in any line of code — **a
metric can be perfectly implemented, perfectly reproducible, and simply not about your
question.**

None of these are exotic. Ten of the eleven are in the measurement code rather than the
system — and the eleventh, the one that was not, is the one no metric could ever have caught.
Every one was found by running something — not by thinking harder, and in four
cases not by reading the aggregates either, which is the part I did not expect. Three were
visible only in transcripts and printed replies; one needed a control run. If you are about to
decide whether multi-agent is worth it, budget as much scepticism for your harness as for the
architectures, spend some of it on raw output rather than summaries, and run the control
*before* you write the conclusion it is meant to test.

---

## 7. What these four actually agree on

Strip the rhetoric and the four sources converge on something fairly specific.

1. **Default to the simplest thing.** Anthropic says it outright; Cognition's single-threaded
   agent is the same advice with a stronger prior; Google's capability-ceiling result makes it
   quantitative.

2. **Measure the single agent first.** Google gives the threshold — coordination's returns
   diminish above a ~45% single-agent baseline. You cannot know which side of that you are on
   without running the single agent.

3. **Split on separability, not difficulty.** Sequential interdependence is the discriminator.
   Cognition's Flappy Bird failure is this exact point told as a story: the bird and the
   background were *not* independent, because they shared an unstated decision about visual
   style.

4. **Coordination is a cost, not a free bonus.** 6.2× the turns for hybrid. A third of
   MAST's failure labels in a category that does not exist for a single agent.

5. **Shared context is necessary and not sufficient.** Cognition's second iteration shows it;
   MAST's inter-agent misalignment category measures it at scale.

Where they genuinely differ is only on how strong the prior should be. Cognition says rule
these architectures out by default. Google says pick the architecture to match the task, and
shows a case where multi-agent wins by 80%. Both can be right: Finance Agent is a
parallel-information task where agents need not agree about anything, which is exactly the
shape Cognition's principles permit.

---

## 8. The one measurement the literature says to take first

Google's capability-ceiling result is the most actionable thing in any of these papers:
coordination's returns diminish once your single agent is already above roughly 45%. You
cannot know which side of that line you are on without running the single agent. So that is
the number I took first, before writing a line of multi-agent code.

On my task — voice-driven search over 50,066 shoes, a simulated shopper from a different
model family pursuing a target it is never shown, 120 sessions over 20 development targets at
three seeds each, with 40 more held out and untouched — the single agent finds an acceptable shoe in the top five in **96.7%** of sessions
against the conventional pipeline's **83.3%**, winning 8 paired comparisons and losing none.
It costs **2,662 ms against 35.5 ms** to first result, about 75×.

Those pipeline numbers are the second set I measured. The first said 80.0%, and 10 paired
losses, until I found that the pipeline had no concept of a negative — told "men's shoes, not
women's" it searched for women's. Fixing that moved the baseline up and shrank the agent's
apparent advantage by about a fifth. Which is the previous section's point arriving in
practice: roughly a fifth of my headline result was the baseline being broken.

Both of those are far above 45%. Read through Google's decision rule, my own result is a
prediction: **adding agents should buy me very little.** That is an uncomfortable thing to
write at the start of a project whose entire purpose is building multi-agent variants, and it
is exactly why it is worth writing down now rather than after.

I will find out, because the point is to test it rather than cite it. The variants are next,
and I will report what happens, including if it is nothing.

It was nothing. Between drafting this and publishing it, I built the multi-agent variants and
ran the comparison, against a pass bar I had fixed in writing beforehand: some variant must
beat the single agent, paired, at p < 0.05. **Nothing did.** The talker-reasoner is 3–0 up at
k=1 (p=0.25); the specialist team is 6–12 *down* at k=1 and 3–1 up at k=5. Not one result
reaches significance in either direction, so the planned router over the multi-agent variants
was dropped and became a router over the pipeline and the single agent, which at least has a
measured difference to route on.

A correction belongs here, because it is the fault I described in section 6 landing on this
post's own evidence. My first version of this paragraph reported that the talker-reasoner tied
the single agent on 60 of 60 sessions and treated that perfect tie as a sign the rig was
sound. It was an artefact: both variants were choosing between two tools, and two tools is
barely a choice. Given four tools each, they disagree on three sessions. The underlying
conclusion survives — the talker still never touches retrieval, so it still cannot change what
gets found, and it still speaks about a third of a second sooner, which is a latency result
rather than a capability one — but the *evidence* I offered for it was worthless, and it was
worthless in the most flattering possible way.

Two caveats I would want applied to anyone else's version of this result. First, **my ceiling
binds**: the single agent is already at 96.7% at k=5, with the easy and medium bands pinned at
1.000, so on this split a k=5 improvement is not measurable even if it exists. The honest
statement is *not measurable here*, not *not real*. Second, the one durable difference between
the architectures was **behavioural rather than scored**: handed the identical four-tool menu,
the specialist team's retrieval agent used the refinement strategy on 83% of turns and the
single agent on 0.9%. Narrowing an agent's job changes what it reaches for. That is a real
finding about multi-agent systems, and the accuracy numbers cannot show it.

Then one more result arrived that I think matters more than the scores. I built a third
retrieval strategy, measured it offline against the other two, and it won clearly — the best
of the lot, at a fraction of the cost of the nearest rival. I put it on every agent's menu and
re-ran the sessions. The specialist team, which refines constantly, picked it **zero times out
of 431 turns**. The single agent with the full menu picked it 8 times out of 430. I predicted
this in writing before the run and it still surprised me to see the zero.

The strategy was not the problem; it is still the best retriever I have when something calls
it. What the agents lack is not a better instrument but the judgement to reach for the right
one — and that is the same wall from the other side, because giving the single agent more
tools made it *worse*, not better. If you are deciding whether to build multi-agent, this is
the shape I would look for first: before adding coordination, check whether your agent can
already choose correctly among the capabilities it has. Mine could not, and every capability I
added after that point was free to ignore.

For here the point is only that Google's threshold made a falsifiable prediction about my
task, I wrote it down before building, and it held.

---

One last thing I did not expect to learn. The most valuable half-hour here was not any of the
four papers. It was checking the numbers everybody repeats about the newest one, and finding
that eight of them were wrong — then turning the same scepticism on my own harness and
finding eleven more. If you are about to make an architecture decision on the strength of a
statistic, go and read the paper. Then go and read your own evaluation code, and the raw
output it is summarising.

---

**Sources**

- Erik S. and Barry Zhang, [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents), Anthropic, December 2024
- Walden Yan, [Don't Build Multi-Agents](https://cognition.com/blog/dont-build-multi-agents), Cognition, June 2025
- Cemri et al., [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657), UC Berkeley, arXiv:2503.13657 (v3, October 2025); [project page](https://sky.cs.berkeley.edu/project/mast/)
- Kim et al., [Towards a Science of Scaling Agent Systems](https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/), Google Research / Google DeepMind / MIT, arXiv:2512.08296
