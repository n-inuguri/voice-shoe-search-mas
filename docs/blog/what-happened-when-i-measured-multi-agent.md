# I built the multi-agent variants. None of them beat the single agent. Here is what I learned instead.

The [previous post](multi-agent-patterns-and-anti-patterns.md) read four sources on
multi-agent systems and ended on a prediction. Google's capability-ceiling result says
coordination's returns diminish once your single agent is already above roughly 45%. Mine was
at 96.7%. So I wrote down, before building anything, that adding agents should buy me very
little, and I fixed a pass bar in writing at the same time: some variant must beat the single
agent, paired, at p < 0.05.

This post is what happened. The short version is that the prediction held and nothing beat
the single agent. The longer version is more useful, because the three most interesting
results are not about which architecture won. They are about a control that could not fail, a
tool nobody picked, and two metrics that between them could not measure the thing I was
trying to measure.

A word on the system, briefly. It is a voice-driven shoe-search assistant over 50,066 shoes
from a public catalogue. A shopper describes a shoe, sees ten results, and refines by voice
until they are happy. Five architectures sit behind one interface: **V0**, a conventional
rules-and-keywords pipeline with no model in it; **V1**, a single agent with retrieval tools;
**V2**, a talker-reasoner, where a small fast model speaks while a larger one searches;
**V3**, a specialist team of four roles; and **V4**, a router. A simulated shopper from a
different model family pursues a hidden target it is never shown. Everything runs locally on
one laptop.

That shopper is the measuring instrument, so it gets measured too. It asks for something its
own hidden target does not have on 2.7% of turns, which is how fast the ground truth drifts
underneath every number below. Three cheaper stand-ins have been tried against it; the most
recent one passed and was still not adopted, because swapping it would have put the earlier
results on a different instrument from the later ones. The run that established that also
found the shopper's prompt had been teaching smaller models to ask for zippers, which is the
sort of thing you only find by pointing the apparatus at itself.

---

## 1. The gate failed

Sixty sessions per variant on the development split, paired on the same target and seed, so
every comparison is like against like. Against V1:

| | k=1 | k=5 |
|---|---|---|
| V2 talker-reasoner | 3-0 up, p=0.25 | 1-0 up, p=1.00 |
| V3 specialist team | 6-12 **down**, p=0.24 | 3-1 up, p=0.63 |

Not one result reaches significance in either direction. The bar was fixed in advance
precisely so this reading could not be negotiated afterwards, and it was not met, so the
router I had planned over V2 and V3 was dropped. V4 became a router over V0 and V1 instead,
which is the one pair with a difference worth trading on: V1 beats V0 by +0.267 at k=1,
19 paired wins to 3, p=0.0009, and costs about eighty-five times the latency, 3,022 ms
against 35.5 ms to first result.

That was the development split. The gate was later re-run exactly as written on a **held-out
split of 40 targets that had never been used while building anything**, three seeds each, 120
paired sessions per variant. It fails again:

| held-out, against V1 on the same four tools | satisfied@1 | satisfied@5 | constraint precision@5 |
|---|---|---|---|
| V2 talker-reasoner | +0.033, p=0.2891 | +0.017, p=0.5000 | +0.013, p=0.1796 |
| V3 specialist team | -0.033, p=0.5966 | -0.017, p=0.7744 | -0.042, p=0.1753 |

Nothing separates in either direction on either split. That re-run also retires a caveat I had
been carrying everywhere: on the development split the easy and medium bands sat pinned at
1.000, so the most I could honestly say about a missing win was *not measurable here*. Held
out, nothing is pinned, satisfied@5 spans 0.592 to 0.817 across the architectures, and the
gate still fails. Same answer from an instrument with room to give a different one.

Three things make that verdict stronger than "no significant difference", and the second two
are the reason this post is not three paragraphs long.

> **Added 2026-11-30, and it cuts against this section.** Everything above is a measurement of
> one 8B model on one laptop. I later ran the same gate once more with only the agents'
> reasoning model swapped for a frontier one, holding the split, the targets, the seed, the
> tool menu, the talker and the simulated shopper fixed. **It reversed.** The specialist team
> beat the single agent by +0.125 on constraint precision@5, 22 paired wins to 6, p=0.0037,
> where the same comparison on the same sessions locally gives -0.035. It cost 6.1x the money
> and 4.9x the wait, it is one metric of three, and it ran at one seed on an endpoint that
> would not let me turn off sampling, so I would not call it settled. But the sentence "the
> gate failed" needs the qualifier *at this model scale*, and I would rather add it here than
> let the post keep the tidier version. The criterion that made the reversal readable was
> written down before the run, which is the same discipline that made the original failure
> worth reporting.
>
> **Added 2026-12-04.** One point cannot tell *needs a bigger model* from *needs a different
> company's model* from *got lucky once*, so I ran a ladder inside a single model family,
> where the only thing changing is size. It cost about twenty cents. The same comparison goes
> **-0.035** at 8B (lost 9-12), **+0.005** at 14B (10-8), **+0.055** at 32B (16-8) and
> **+0.125** at the frontier model (22-6, p=0.0037). It rises at every step and the sign flips
> between 8 and 14 billion. Only the top arm clears the bar, so the verdict above still stands
> as written; what changes is that I can now say the boundary is somewhere above 32B on this
> task rather than only that it exists somewhere. Three points inside one family is an
> ordering and not a trend: the ladder is missing its control, the hosted copy of the local
> 8B model, and its top rung was abandoned part-way when the hosted account ran out of credit.
> I am leaving both gaps visible rather than running a fifth arm to tidy the picture.

---

## 2. The control that could not fail

Here is the mistake I would most like other people to avoid.

Before the gate, I had a result I was proud of. V2 tied V1 on **60 of 60 sessions**: zero
wins, zero losses, identical result sequences in every single one. I treated that perfect
agreement as evidence the rig was trustworthy. Of course the talker ties, I reasoned, because
it never touches retrieval. The tie was structural, and a structural tie showing up exactly
as predicted means the apparatus works.

It was not evidence of anything. Both architectures were choosing from a menu of **two**
tools, and with two tools there is barely a choice to make. When I later gave every variant
the same four tools, so the comparison was about architecture rather than toolbox, V1 and V2
started disagreeing on three of the sixty.

**A control that cannot fail is not a control.** The uncomfortable part is the shape of it: a
perfect, suspiciously clean result is the most persuasive kind, and it is also the kind most
likely to be measuring nothing. I had the explanation ready before the number arrived, which
is how it slipped past.

That tool-parity change produced a second result I did not expect. Giving the single agent
*more* tools appeared to make it **worse**: 0.967 satisfied@5 with two tools against 0.900
with four, and 0-4 on paired sessions. Hold that thought for section 4.

> **Correction, added after the held-out run.** That result did not replicate, and I am
> leaving the claim above standing rather than quietly deleting it. On sixty dev sessions the
> four-tool agent looked worse, but 0-4 out of 60 carries p=0.125, and the word *worse* was
> doing work the number could not support. Re-run on 120 held-out sessions, the two are
> **level**: +0.000 at k=1 (6-6), +0.017 at k=5 (3-1, p=0.6250), -0.000 on constraint
> precision (15-17, p=0.8601). The extra tools are not harmful, they are simply useless, and
> they cost 339 ms a turn. The decision to ship two tools stands; the reason I gave for it
> was wrong. I had a tidy story (more choices, worse choosing) and an underpowered number
> that agreed with it, which is the cheapest way there is to be confidently wrong.

---

## 3. The one difference the scores could not show

Handed the identical four-tool menu, V3's retrieval specialist used the refinement strategy
on **83% of turns**. V1 used it on **0.9%**.

Same tools, same model weights, same prompt-level access to everything. The only difference is
that V3's retrieval agent has one job and V1's agent has several. **Narrowing an agent's job
changes what it reaches for**, and it changes it by nearly two orders of magnitude.

On the development split that bought V3 the best satisfied@5 of the three (0.933) and the
best hard-band score, while costing it the worst k=1 result, at 2.6 times the model calls and
3.1 times the tokens.

**The accuracy half of that did not survive the held-out run. The behavioural half did.** Over
120 held-out sessions V3 is last of the three on every metric, 0.783 satisfied@5 against the
single agent's 0.800 and the talker-reasoner's 0.817, for 38.9 model calls and 10.2 seconds a
turn. Only the hard band holds, where it ties V2 at 0.462 against V1's 0.436. So the
composition habit is real, and on a split that was never used to build anything it does not
pay for itself.

I think this is the most transferable finding in the project, and no accuracy number shows
it. If you are evaluating architectures only on outcome metrics, this difference is invisible
to you, and it is the thing that actually distinguishes them.

---

## 4. The best tool I had, nobody picked

I then built a third retrieval strategy, a classical relevance-feedback method that moves the
query toward the shoes on the page that match the request and away from the ones that do not.
Measured offline against the other two strategies on 400 mined query pairs, it won clearly: it
was the best of the three and ran at a fraction of the cost of the nearest rival.

I put it on every agent's menu and re-ran sixty sessions per variant, about 430 turns each.

**The specialist team picked it zero times out of 431 turns.** The single agent with the full
menu picked it 8 times out of 430.

I had predicted in writing that the offline win would mostly not transfer, because these
agents overwhelmingly do not refine, and a strategy that is never selected cannot help. It
still surprised me to see the zero. Note that V3 is the variant that refines *constantly*: it
composed on 281 turns and rewrote on 79. It had the better tool available on every single
turn and never took it.

### So why not?

Three candidates, with very different implications. The menu, the prompt, or the model. The
third mattered most: if an 8B model simply cannot choose between tools, then every
architecture result above is a result about that model rather than about architecture, and
the honest thing would be to say so in those words.

The cheapest experiment that could tell them apart turned out to be a stateless probe. Sixty
real decision points replayed out of a finished run, one model call each, no retrieval and no
simulated shopper, four arms each changing exactly one thing. Ten minutes, against the two and
a half hours a session run costs.

What licenses the whole thing is that the control arm reproduces what it replaces. Run with
the shipped prompt and menu, it refines on 8.3% of turns against the real run's 8.4%, and
sends 20.0% of those to the strategy in question against the real run's 22.2%. A stateless
probe with no memory reproduced a two-and-a-half-hour run's tool distribution.

| arm | refines | share going to the new strategy | floor |
|---|---|---|---|
| as shipped | 8.3% | 20.0% | 92.9% |
| **menu order changed** | 15.0% | **66.7%** | 85.7% |
| menu wording changed | 56.7% | 52.9% | 85.7% |
| one line added to the prompt | **75.0%** | 20.0% | 85.7% |

**The model is exonerated.** The "floor" column is fourteen hand-written turns where the
coarse call has one defensible answer, such as an opening request that must be a fresh search
or "the third one but in black" that must be a refinement. The model gets twelve or thirteen
of fourteen in every arm. It can make the call.

**Moving one line up the menu, changing no words, took the strategy from 1 pick to 6**, and
from 20% to 67% of all refinement choices. Here is why, and it is embarrassing in hindsight.
The three refinement tools were described like this:

```
search_composed(item_id, feedback)   - take one shown shoe and change it
search_rewritten(item_id, feedback)  - describe one shown shoe changed, then search for that
search_relevance(item_id, feedback)  - change one shown shoe, using the whole page to judge what fits
```

They are the same sentence. With nothing to tell them apart, the model took whichever came
first. That is the whole of the zero.

So **"the agents cannot choose" becomes "the menu could not be chosen from"**, and it is the
same wall as the tool-parity result in section 2 seen from the other side. There, adding tools
bought the single agent nothing. Here, adding the best tool available changed nothing. Both say
these agents cannot tell which instrument a turn calls for, and the fix is not a better
instrument.

One honest caveat, which is why I did not ship the reordered menu as an improvement:
**nothing here shows that a better distribution scores better.** There is no oracle saying
which refinement tool a given turn deserves. The arms establish that the picks are an artefact
of presentation, not that fixing the presentation helps accuracy. Claiming the win then would
have been the same error as section 6 below, one level up.

> **Resolved, after this post first went up.** I ran the session the caveat asked for: 240
> sessions, two arms differing only in the order of the menu. The distribution moved exactly
> as the probe predicted, the strategy going from 8 picks to 40 and from 22% to 58% of
> refinements. **No metric separated.** satisfied@1 -0.067, satisfied@5 +0.017, constraint
> precision -0.020, none of them distinguishable from zero, at identical cost. So the menu
> stays as it shipped, and the caveat turned out to be the whole of it: presentation decides
> what these agents reach for, and what they reach for did not decide the outcome.
>
> The specialist team was stranger. The reorder never reached it at all: it picked the
> strategy **0 times out of 374 refinements** with the tool sitting third, exactly as it had
> with it sitting fifth. Its retrieval prompt names the two competing tools in its guidance
> line and uses one of them in its worked example, and `search_relevance` appears nowhere
> except in the rendered menu. **A tool named in the prompt beats a tool moved up the menu.**
> The zero in this section has two causes, and only one of them is position.

If you are deciding whether to build multi-agent, this is the shape I would look for first.
**Before adding coordination, check whether your agent can already choose sensibly among the
capabilities it has.** Mine could not, and every capability I added after that point it was
free to ignore.

---

## 5. Labelling the failures, and the worst one is the baseline's

[MAST](https://arxiv.org/abs/2503.13657), the Multi-Agent System Failure Taxonomy, is
fourteen failure modes in three categories, built from 1,600+ annotated traces. I labelled 240
sessions and 1,732 turns against it, using deterministic rules over the traces and the
catalogue rather than the paper's LLM-as-judge. Rules because these are predicates over data I
already have, which makes them free, reproducible and unit-testable, and because by this point
in the project I did not need another instrument I could not see inside.

Per 100 turns:

| mode | V0 | V1 | V2 | V3 |
|---|---|---|---|---|
| disobey task specification | 29.0 | 27.8 | 29.9 | 30.1 |
| **step repetition** | **55.5** | 7.1 | 8.2 | 3.3 |
| loss of conversation history | 37.6 | 43.0 | 41.8 | 45.9 |
| unaware of termination conditions | 9.7 | 10.5 | 9.8 | 10.9 |
| false attribute claims | 4.6 | 1.9 | n/a | n/a |

**The single largest failure label in the project belongs to the conventional pipeline.** V0
shows a byte-identical page of results on 55.5% of its turns. Say "something a bit dressier"
and the same ten shoes come back, silently, because no keyword matched and the query never
changed. I had been demonstrating that as an anecdote for weeks. It is more than half of every
conversation V0 has.

Two things about the restraint in that table, because they are the point of using a taxonomy
rather than inventing one.

**Five of the fourteen modes are not detectable from my traces, and the report says so rather
than printing a number.** Three of them need the messages agents send each other, which my run
files do not record. Printing 0.0% for "ignored other agent's input" would read as a clean
bill of health for something I cannot see. Six more are marked not-applicable for V0 and V1,
which have no second agent to misread.

**And one of the project's own hypotheses turned out to be unanswerable as posed.** I had
written, back at the start, that a critic should reduce the rate of false attribute claims.
Only V3 has a critic. But V2 and V3 speak exactly once per turn, and that once is *before*
retrieval: the talker is handed no results on purpose, precisely so it cannot invent any.
**Neither ever tells the shopper what was found.** There is no claim about the results for a
critic to catch. The hypothesis cannot be tested on the architectures it was about.

That also reframes V2's case. Its selling point was speaking about a third of a second before
the results appear. The head start is real. What arrives in it is a restatement of the
shopper's own request, not a description of anything. It is not a faster description. It is a
different and emptier sentence.

### Three drafts of those detectors were wrong

Worth saying plainly, because it is the same lesson as section 2. My first detector for
"disobeys its role" counted any first-person opening and scored **99.8%**. Then I read the
talker's prompt, which *instructs* it to say what it is about to go looking for. My first
false-claim detector scored **43.5%**, until I read the flagged lines and found "athletic
shoes" being called a false claim against a page of *Sneakers and Athletic Shoes*. My second
role detector counted near-verbatim restatement and scored **16.4%**, until the architecture's
own documentation turned out to specify restatement.

All three failed the same way: **they labelled prompted behaviour as failure.** All three were
caught by reading raw output rather than the aggregate. The tests I eventually wrote are
mostly tests asserting that specific things are *not* failures, which is an odd-looking test
suite and the right one.

---

## 6. Two metrics that bracket the answer without covering it

Every comparison above carried a caveat I got tired of writing: *not measurable here*.

The primary metric asks whether any acceptable shoe appears in the top five. It **saturates**.
The easy and medium difficulty bands sit at 1.000 for every architecture, leaving four
sessions of headroom in a run of sixty. You cannot detect an improvement against a ceiling,
so the honest statement was always "not measurable", which is weaker than a result.

The obvious alternative is to ask for the exact target shoe. That is worse. It **floors**:
0.000 at k=1 for every architecture and between 0.017 and 0.033 at k=5. Roughly 125 shoes in
this catalogue satisfy any four-attribute description equally well, so the specific target is
essentially never retrieved by anybody.

So the two metrics I had **bracketed the useful range without covering it**. One could not go
up, the other could not come off the floor. That diagnosis is worse than "my task is too
easy", and it took embarrassingly long to see, because each metric looks reasonable on its
own.

The fix was not a harder dataset. It was counting *how much* of the page satisfies the
target's constraints, rather than whether any of it does, and taking the best page a session
produced:

| | mean [95% CI] | at ceiling | at floor |
|---|---|---|---|
| V0 | 0.437 [0.360, 0.510] | 4/60 | 10/60 |
| V1 | 0.577 [0.503, 0.647] | 9/60 | 6/60 |
| V2 | 0.597 [0.523, 0.667] | 11/60 | 5/60 |
| V3 | 0.530 [0.450, 0.603] | 7/60 | 4/60 |

One label matters here, because I got it wrong once already. V1, V2 and V3 in that table are
the **four-tool** variants from the re-validation, which is what tool parity requires if the
comparison is to be about architecture; V0 is from the pilot, since V0 has no tool menu to
equalise. Paired, that V1 over V0 is **+0.140 [+0.060, +0.217], 29 wins to 10**, where the
saturating metric gave 8-0. Roughly five times the usable comparisons out of the same
sessions. The *shipped* two-tool V1 scores higher on the same metric, 0.603, and I keep the
two apart on purpose: quoting one agent's number under the other's name was one of three
citation errors I found later by re-deriving every figure from the run files.

Two things make this worth more than a harder split would have been. It is computed from runs
**already on disk**, so every comparison I had already recorded gained resolution
retroactively, where regenerating the task would have invalidated them instead. And **it
changed no verdict**. No variant beats V1 on the new metric either. That is the same answer
from an instrument that could have given a different one, which is worth considerably more
than the same answer from an instrument that could not.

---

## 7. The one thing that worked, and why it is not "routing works"

Everything above is negative. The last piece is not, and the reason it worked is more
specific than the result.

The original plan had a hybrid router, V4, sending easy turns to the cheap pipeline and hard
ones to a multi-agent variant. Section 1 killed that: a router whose expensive branch is not
better than the single agent can only lose, because it adds a classifier's mistakes and
latency and buys nothing. So I rebuilt V4 around the one pair I had an actual measured gap
between, the conventional pipeline and the single agent. V1 beats V0 by 0.267 at k=1, 19
paired wins to 3, and costs about 85 times as much per turn. That is a real trade, and a
router is exactly the shape of thing that exploits a real trade.

The question was what the classifier should be. The obvious move is to ask a model which
branch to take, and the obvious move is self-defeating: you have paid the expensive branch's
price before you have chosen, so the best you can do is the single agent plus overhead.

The classifier had to be free. Section 5 handed me one. The baseline's characteristic
failure is showing a **byte-identical page again**, on 55.5% of its turns against the single
agent's 7.1%. That is not random, and I knew when it happened: when V0's parse finds nothing
new to search with. V0's parse is a vocabulary lookup costing microseconds.

So V4 parses the turn. If the parse adds or changes a constraint, V0 has something new to
search with and gets the turn. If it does not, V0 would repeat itself, so the single agent
gets it. **The router predicts the baseline's known failure instead of guessing at
difficulty.**

Over 60 development sessions and 438 turns it splits the traffic 47.3% to V0 and 52.7% to V1,
and it ties the single agent at every k:

| | V0 | **V4** | V1 |
|---|---|---|---|
| satisfied@1 | 0.467 | **0.750** | 0.733 |
| satisfied@5 | 0.833 | **0.950** | 0.967 |
| constraint precision@5 | 0.437 | **0.597** | 0.603 |
| model calls per session | 0 | **7.7** | 14.0 |
| tokens per session | 0 | **2,145** | 3,695 |
| mean turn to results | 38 ms | **1,619 ms** | 3,030 ms |

Paired against the single agent: 8-7 at k=1, 1-2 at k=5, 1-1 at k=10, every p at 1.00, and on
the metric with headroom **-0.007 [-0.073, +0.060], not separated**. Against the baseline:
**20-3 at k=1, p=0.0005**, and **+0.160 [+0.107, +0.217], 31-2** on constraint precision.

So it holds the single agent's accuracy for **45% fewer model calls, 42% fewer tokens and 47%
less mean latency per turn**. The classifier costs **0.92 milliseconds in total across all 438
turns**.

The held-out split says the same thing with lower numbers all round, which is what a split
nobody tuned against is for. V4 ties the single agent on satisfied@1 (0.592 against 0.592,
14-14 paired), on satisfied@5 (0.767 against 0.783) and on constraint precision@5 (0.492
against 0.488, 28-28), and beats the pipeline by +0.258 at k=1, **31 paired wins to none**,
at 1,801 ms a turn against 2,788 ms.

Two things keep me honest about it.

**Read the mean, not the median.** V4's median turn is 2,454 ms against 3,022 ms, which looks
like a thin 19% win. That is an artefact: 52.7% of turns land in the expensive branch, so the
median sits inside that branch and barely moves. The mean is where the saving is visible, and
it is the mean that reflects what you pay.

**It is one result, and it is a dividend of the failure labelling.** The win did not come from
routing as an idea. It came from having measured a specific failure mode well enough to
predict it for free. A router built on an intuition about which turns are "complex" would have
had no such premise, which is exactly why I refused to build one until something was worth
routing to. If you take one thing from this section, take that: **the cheap classifier was
possible because the instrumentation had already told me precisely when the cheap branch
fails.**

---

## What I would tell you to do

1. **Take the single-agent number first, and write your prediction down before you build.**
   The literature gives you a threshold worth checking yourself against, and a prediction
   recorded in advance is the only kind that can be wrong.
2. **Fix your pass bar in writing before the numbers exist.** Mine failed, and because it was
   fixed in advance I could not talk myself out of it afterwards.
3. **Check your agent can choose among the capabilities it already has**, before adding
   coordination or capabilities. Mine could not, and the cause was five tool descriptions that
   were indistinguishable from each other.
4. **Distrust your clean results hardest.** The control that ties perfectly, the metric that
   reproduces, the number that confirms what you expected. Two of my three worst measurement
   errors looked like successes.
5. **Read raw output, not just aggregates.** Every detector error above was invisible in the
   summary statistics and obvious in the first ten lines of raw text.
6. **Spend the effort on measuring failure, not only on measuring success.** The only thing
   that worked here was built out of a failure mode I had measured precisely enough to
   predict for free. Good instrumentation did not just tell me what was broken; it handed me
   the fix.

The headline result of this project so far is a negative one: on this task, with these models,
on this hardware, multi-agent architectures do not beat a single agent, and I cannot
distinguish them at p < 0.05 even with a metric that has room to show it. I would not
generalise that past my own task.

The one thing that did work was not a multi-agent system either. It was a router with no model
call in it, and it worked because section 5 had told me exactly when the cheap branch fails.
Holding the single agent's accuracy at roughly half its cost is a decent result, and it came
out of the measurement work rather than out of the architecture work.

What I would generalise is everything in sections 2, 4 and 6, which is not about multi-agent
systems at all. It is about how hard it is to measure anything honestly, how much of the work
is checking the instrument rather than reading it, and how often the instrument is the thing
that turns out to be broken. **Twenty-two times, in my case, against one genuine bug in the
product.** The previous post said eleven, which was the count when it went up; the three
broken failure detectors in section 5 are three of the eleven that have arrived since. The
tally is kept because it keeps surprising me, and the arithmetic in it was itself wrong once,
which is about as on-the-nose as this project gets.
