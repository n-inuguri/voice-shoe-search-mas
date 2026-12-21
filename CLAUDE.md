# CLAUDE.md: voice-shoe-search-mas

## What this is

A voice-driven, multimodal shoe-search assistant. The shopper describes a shoe by voice; the system retrieves from a catalogue and refines the results turn by turn from spoken feedback until the shopper is happy.

It is built as an experiment platform. We compare a conventional NLU pipeline, a single agent, and several multi-agent architectures on accuracy, latency and cost. Findings are written up later: two blog posts and a technical report.

Owner: Nagendra. This is a solo project.

Read these before doing anything: `docs/architecture/architecture.md`, `docs/decisions.md`, `docs/plan.md`.

## Hard constraints

1. **Local-first, open-source models by default.** Hosted or cloud models only for small, explicit reference runs.
2. **Total hosted spend cap: 100 USD.** Never start a paid run without asking first, and never leave one running unattended.
3. **Hardware: Apple Silicon M5 Pro, 24 GB.** Check a model's size before pulling it and ask before downloading anything over 1 GB. Ollama does serve overlapping requests to different models, so a fan-out really is concurrent, but the models share one GPU and so concurrency buys little wall clock: V2's talker takes 211 ms standalone and ~1,700 ms with the reasoner beside it. **Never assert serialisation; quote the `model_concurrency` the run itself measured.** *(Corrected 2026-12-15: this said "Ollama answers one request at a time, so agents do not run in parallel locally". Two 60-session pilots had already measured 1.63x to 1.75x and the harness was printing a caveat that contradicted its own run.)*
4. **No client data.** Public datasets only. Verify the license of every dataset and model and record it in `docs/licenses.md`.
5. **Never commit** `data/`, model weights, audio, `.env` or credentials.
6. **Never put personal, financial, organisational or client details in any tracked file**: docs, code comments, commit messages, notebooks. Such notes go in `private/`, which is gitignored.

## Architecture in brief

- Offline: ingest UT Zappos50K, embed images (Marqo-FashionCLIP and an OpenCLIP baseline), build FAISS indexes and a SQLite attribute store. **VLM enrichment of a ~5k subset is specified but not built**: it was gated 2026-11-27, passed, and deferred by the owner (D55).
- Online turn: push-to-talk, faster-whisper, an architecture (V0 to V4) behind one streaming interface, shared retrieval tools, TTS, results grid.
- Variants: V0 conventional pipeline, V1 single agent with tools, V2 talker-reasoner, V3 specialist team, V4 a V0/V1 router (D43 re-aimed it; the hybrid over V2 and V3 was dropped when D40's gate failed).
- Refinement strategies for spoken feedback, so called because each one needs a shoe already on screen and none of them is a retrieval mechanism: all three build a query for the single text-to-image vector search every architecture shares. S1 embedding composition, S2 LLM rewrite, S3 Rocchio-style relevance feedback. **Reciprocal-rank fusion of the image and caption indexes is specified in D5 and exists nowhere in the repo**, since its only purpose was fusing in the caption index that enrichment would have built.
- Evaluation: a simulated shopper (a different model family from the system's LLM) pursues a hidden target shoe. Metrics: success@k, turns, latency p50 and p95, calls and tokens, false attribute claims, word error rate.

## Working rules

- **Eval-first.** A variant is not done until the harness runs it and writes metrics.
- Everything an architecture does goes through the shared interface. Every model call goes through the model router and emits a trace span.
- Seeds live in config. Cache expensive artifacts under `data/cache`, keyed by content hash.
- Python 3.12 or newer, uv, pytest, FastAPI, type hints.
- **Orchestration uses LangGraph for V1 to V3 (D13, confirmed 2026-11-19).** V0 and **V4** (D51), the model router, retrieval tools, tracing and the eval harness stay framework-free. Every model call still goes through the model router, so nothing is hidden from the trace. Do not add CrewAI or a second agent framework. Verify the current LangGraph version and license before adding it, and measure framework overhead separately from model latency.
- Plan before large changes. Keep commits small. Write tests for retrieval and metrics.
- Record findings in `docs/lab-notebook.md` as they happen: dated bullets with numbers and the config used. This feeds the blog posts and the technical report.
- When a decision changes, update `docs/decisions.md`. Do not silently diverge from the architecture.
- When unsure about a model name, version, license or price, verify it instead of assuming. These change quickly.

## Planned layout

```
src/shoesearch/   catalogue/  retrieval/  speech/  agents/  llm/  api/  tracing/
web/              minimal UI
eval/             simulator, harness, metrics, analysis   (eval/runs is gitignored)
experiments/      settle a build question before building on it (not system evaluation)
data/             gitignored: datasets, indexes, caches
docs/             architecture/, report/, decisions.md, plan.md, licenses.md,
                  lab-notebook.md
tests/
```

## Previous milestone: M1, baseline retrieval, complete 2026-11-18 (GO)

Retrieval finds the right *kind* of shoe reliably (~20x chance on natural-language attribute
precision@10) but cannot single out one shoe: ~125 satisfy any four-attribute description
equally. S1 composition roughly doubles both baselines, so **refinement is the mechanism, not
a feature**. Decisions D14 to D19.

## Previous milestone: M2, voice and a real baseline, complete 2026-11-26 (due Fri 2026-11-27)

**All six must-haves and both remaining stretch items done, one day early, at zero cloud spend.**
Only the VLM enrichment stretch item is unstarted, and it is carried forward. Full numbers in
`docs/lab-notebook.md`; decisions D20 to D48.

Four things M2 established, in the order they matter:

1. **The single agent beats the conventional pipeline and the multi-agent variants do not beat
   the single agent.** V1 0.967 satisfied@5 [0.917, 1.000] against V0's 0.833, 8 paired wins to
   0, at ~100x the latency. D40's gate, fixed in writing beforehand, **failed**: no variant
   reaches p < 0.05 against V1, so V4 became a V0/V1 router (D43). The literature's prediction,
   written down before building, held.
2. **The deficit is tool *selection*, not tool quality.** S3 is the best refinement strategy
   measured offline and was picked 0 times in 431 turns by V3 and 8 in 430 by V1-full (D48).
   Giving V1 more tools made it *worse* (D43a). Both are the same wall. No further retrieval
   strategy gets built until an agent can be shown to choose the right one.
3. **The one durable architecture finding is behavioural, not scored.** Given the identical
   menu, V3's retrieval specialist composes on 83% of turns and V1 on 0.9%. Narrowing an
   agent's job changes what it reaches for; no accuracy number shows this.
4. **The ceiling binds.** Easy and medium satisfied@5 are pinned at 1.000, so a k=5 win is not
   measurable on the dev split even if real. Say *not measurable here*, never *not real*.

**Eleven apparatus faults** were found in M2: ten in the measurement, one (D44) in the product
while the measurement stayed right. The instrument has been wrong more often than the system.
Two of the eleven are worth carrying as rules: a control that cannot fail is not a control
(the vacuous V1/V2 tie), and a metric can be perfectly implemented and simply not about your
question (cons@10 could not see negation, D45).

Carried into M3 from M2:
- VLM enrichment on a ~5k subset, the one unstarted M2 stretch item.
- *(Removed 2026-11-27: this said D21 was still proposed and needed confirming on recorded
  audio. It was already settled inside M2. Recorded audio overturned D21 on 2026-11-20, D23
  fell the same day because its measurement had VAD off, and **D24 is Agreed since
  2026-11-23**: `medium.en`, mps, float16, beam 5, `vad_filter=True`.)*
- H5 (false attribute claims) is still unimplemented.
- The ceiling problem: a held-out split, a k=1-weighted metric or a near-duplicate catalogue
  subset would make V3's k=5 advantage measurable and let D40's gate be re-run.

### M2's checklist, as it was delivered

Voice and a real baseline. A spoken session works end to end and its latency is measured.

Must:
- [x] Confirm or drop D13 in a half-day spike before building on it (done 2026-11-19:
      **confirmed**. langgraph 1.2.23, MIT, 32 MB over 34 permissive packages; overhead
      +0.80 ms per turn, 0.010% of the 8 s budget; the router chokepoint holds. The spike
      also found the M1 tracer is wrong under fan-out, with 1 of 4 spans parented, recorded
      as D20, to land before V2)
- [x] faster-whisper STT and an open TTS voice (done 2026-11-19: `src/shoesearch/speech/`,
      `medium.en` on Metal 427 ms p50 and Kokoro at realtime factor 0.09, both behind
      protocols with fakes; licences recorded, downloads asked for. The checkpoint
      was chosen on synthetic speech and **recorded audio then overturned it**: D21 to D23
      on 2026-11-20, D23 to **D24 (Agreed 2026-11-23)** once the measurement was redone
      with VAD on, which changes transcripts rather than only trimming silence. Replicated
      2026-11-27. D22 records that speech emits MODEL spans without passing through the router)
- [x] V1 end to end with push-to-talk and a minimal UI, every model call through the router
      (done 2026-11-20: `src/shoesearch/api/` + `web/`. Browser `AudioWorklet` capture to a
      WAV, so no audio codec is needed either side (D27); turns stream as the same `Event`
      objects the harness consumes. V1 thinks with `qwen3:8b` (D26) and is now a LangGraph
      graph, as D13 says. **3.4-5.0 s per turn** against the 8 s budget. The real model
      exposed a defect the fake had hidden: V1's reply prompt was handed raw item ids, so it
      told a shopper "no specific leather shoes were listed" beside a grid of leather shoes)
- [x] Warm the encoder at startup, and show the cold start gone in a trace (done 2026-11-19:
      first search 5,880 ms -> 22.8 ms, load now a visible `encoder.warm` span; `--no-warm`
      reproduces the old behaviour)
- [x] LLM shopper simulator v1, a different model family from the system's own (D8), behind the
      existing `Shopper` protocol (done 2026-11-20: `LLMShopper`, `llama3.2-vision:11b`,
      D28. `--shopper llm` and `--agent-backend ollama` on the harness, so both halves of
      a V0-versus-V1 comparison can be real at once. It says things a slot table cannot,
      such as "a bit of a block heel", and its own spend is kept out of the architecture's. The
      first run charged the shopper's thinking to V0 as 8.8 s of orchestration overhead;
      `eval.apparatus` spans fix it, the same way startup spans were already fixed)
- [x] Pilot on the 20 dev targets; per-turn latency baselines with p50 and p95
      (done 2026-11-20, re-run on the corrected split, then again on a baseline that
      understands negation (D31): 120 sessions, 855 turns,
      `eval/runs/pilot-dev-negation-fixed.json`. **V1 beats V0 on satisfied@5, 0.833
      [0.733, 0.917] against 0.967 [0.917, 1.000], and 8 paired wins to 0**, and
      costs ~85x in latency, 35.5 ms against 3,022 ms to first event. **H4's shape
      depends on k**: at k=5 the agent helps most where satisfying shoes are scarce,
      at k=1 it barely helps there at all. The first pilot exposed three faults, all in
      the measurement: difficulty bands **anti-correlated** with satisfied@k (fixed,
      D29), a dev split silently holding 18 targets rather than 20 because `20 // 3`
      drops the remainder (fixed), and negation in 32% of turns with 24.6% feeding V0 a
      negated catalogue value as a positive constraint (recorded, **not** fixed))
- [x] Lab-notebook entries as results land (ongoing; six entries dated 2026-11-19 and
      2026-11-20 cover the checkpoint spike, the voice loop, the LLM shopper, the pilot,
      the re-banding and the V0 negation defect)

Stretch:
- [ ] VLM enrichment as an overnight job on a ~5k subset (unstarted in M2, carried to M3, and
      **gated in M3 on 2026-11-27 then deferred by the owner**: the gate passed, nothing is
      built, see D55)
- [x] Retrieval strategy S2 (LLM rewrite), the comparison S1 now has a number to beat
      (done 2026-11-26: `src/shoesearch/retrieval/rewrite.py`, reachable as `search_rewritten`.
      Beats S1 on cons@10 by +0.026 [+0.002, +0.050] held out, at ~485x the cost; both stay
      (D41). The larger finding is negative: a prompt fix that demonstrably stopped the model
      *adding* instead of replacing did not move the metric, because a dense vector has no
      syntax for "without", the same wall V0 hit at the slot layer (D31).
      Then used in the re-validation under tool parity (D42), which **failed D40's gate**:
      no variant beats V1 at p < 0.05, so **V4 is a V0/V1 router** (D43))
- [x] Retrieval strategy S3 (Rocchio relevance feedback), built and measured in sessions
      (done 2026-11-26: `src/shoesearch/retrieval/rocchio.py`, reachable as `search_relevance`.
      Best strategy offline, with cons@10 0.157 held out against S2's 0.141 and S1's 0.115, at
      ~350x less cost than S2, and the only one that can express absence (D45, D46). The
      sharp negation rule won on dev and lost on held out, so it is built and off (D47).
      **In sessions it changes nothing, because nothing picks it**: 8 of 430 turns for
      V1-full, **0 of 431 for V3**, which had it on its menu throughout. The bottleneck is
      tool *selection*, not tool quality, D43(a) from the other side, so no further
      retrieval strategy is built until an agent can be shown to choose the right one (D48))


## Previous milestone: M3, why the agents choose badly, complete 2026-11-27 (due Fri 2026-12-04)

**All four must-haves and all three stretch items closed, a week early, at zero cloud spend.**
Decisions D49 to D55.

Why the agents choose badly, and the hosting decision. V2 and V3 already passed the shared
harness, so M3 was never about building variants: D43 and D48 changed what was left.

Four things M3 established, in the order they matter:

1. **A router over V0 and V1 holds the single agent's accuracy at about half its cost, and it
   is the project's only positive architecture result.** V4 ties V1 at every k and on both
   metrics while beating V0 20-3 at k=1 (p=0.0005), for 45% fewer model calls and 47% less
   mean turn latency. **The reason is the finding, not the result**: the router predicts V0's
   *measured* failure mode (a byte-identical page on 55.5% of turns, D50) rather than guessing
   at difficulty, so the classifier is a vocabulary lookup costing 0.92 ms across 438 turns.
   The win is a dividend of the failure labelling (D54).
2. **The tool-selection deficit is presentation, not capability.** A stateless probe reproduces
   the session run's distribution to 8.3% against 8.4%, and moving one line up the menu takes
   `search_relevance` from 20.0% to 66.7% of refinement picks. The floor is 85.7% to 92.9%, so
   `qwen3:8b` can make the call and M2's architecture results stand as results about
   architecture (D49).
3. **The ceiling lifts with a metric rather than a harder split, and retroactively.** The
   diagnosis was worse than "too easy": `satisfied@5` saturates *and* `success@k` floors, so
   the two metrics bracket the useful range without covering it. Best-turn constraint precision
   sits between them, is computed from runs already on disk, and changed no verdict (D52).
4. **The instrument is still wrong far more often than the system.** M3 added five apparatus
   faults to M2's eleven: three wrong MAST detectors, three citation errors where a figure was
   right at its source and wrong where it was quoted (D53), a milestone checklist that asserted
   a decision superseded four days earlier, and three separate defects inside one gate (D55).
   Running total: **fifteen against one genuine product bug.** *(Corrected 2026-11-28: this
   said twelve, which does not reconcile with its own components. M2 contributed ten apparatus
   faults plus D44, which is the product one; M3 added five; 10 + 5 = 15. M4 has since added
   two (D59, D60) and two more on 2026-11-30 (the shopper prompt's worked example, D61, and
   the trace file keyed by split alone, which silently deleted every earlier run's spans,
   found by the hosted arm, D62), and one more on 2026-12-01 (the hosted backend had no
   retry and the harness wrote its run file only at the end, so two transient provider
   blips destroyed 200 of 240 paid-for sessions: two defects, one incident, counted as one
   fault), and one more the same day (the retry built that morning did not catch a bare
   `TimeoutError`, which is an `OSError` and not a `URLError`, so a rung died on wake from
   sleep having kept nothing), and one more that evening (the retry knew HTTP's transient
   statuses but not the provider's: 520 to 527 are Cloudflare's codes, and three further
   rungs died on a 521 or 522 whose body carried a 429 or a 504 the retry already knew, so
   it had waited out the real failure and raised on the wrapper -- counted together with the
   spans in the same incident, which were one write after the last session and so were lost
   entirely by every rung that died), and one more on 2026-12-21 (the eval reports opened the
   catalogue at import time and two tests needed it outright, so the suite could not run on a
   machine without the dataset, which is the one property of the instrument nobody could test
   here), and one more the same day (the hosted report's sampling-mismatch detector tested for
   two reasoning configs and silently passed a third, so an arm that ran at `effort=low` was
   reported as matching the local configuration on an axis it missed, and the technical
   report's prose said two axes while the instrument that is supposed to compute that caveat
   said one), so the count at the time of writing is **twenty-four against one**. An
   arithmetic error in the tally of errors, found while drafting the technical report, which
   is itself the pattern this line exists to record.)*

Carried into M4 from M3:
- **VLM enrichment**: gated and passed, then deferred by the owner. Nothing built (D55).
- **H5's hypothesis stays unanswerable as written**, because V2 and V3 speak once per turn
  before retrieval, so they never describe results and a critic has no claim to catch (D50).
- *(Settled 2026-11-27: this said **D49 stays Proposed**, which it no longer is. The session
  run it asked for was run and **D49 is Rejected**: arm B moves V1-full's distribution as
  predicted and nothing separates on any metric, so the menu does not change. On V3 the
  reorder does not land at all, because `RETRIEVAL_PROMPT` names the two competitors, so
  **D48's zero has two causes and only one is position**, D56.)*
- Reciprocal-rank fusion is specified in D5 and the architecture and **exists nowhere in the
  repo**. It had one purpose, fusing the image and caption indexes, and enrichment is deferred.

### M3's checklist, as it was delivered

Must:
- [x] Failure labelling against the MAST taxonomy (done 2026-11-27: `eval/failure_labels.py`,
      deterministic rule detectors over 240 sessions and 1,732 turns, 22 tests. **The largest
      failure mode in the project belongs to V0**: a byte-identical page on 55.5% of turns,
      against V1's 7.1% and V3's 3.3%. **H5 measured at last** -- false attribute claims on
      4.6% of V0 turns and 1.9% of V1's -- and **its hypothesis is unanswerable as written**,
      because V2 and V3 speak once per turn, before retrieval, so they never describe results
      and a critic has no claim to catch. Five modes are undetectable from a run file and
      print as such. D50)
- [x] V4 as a V0/V1 router (D43), with the routing decision traced and its classifier's errors
      measured separately from the branches' latency (done 2026-11-27:
      `src/shoesearch/agents/v4_router.py`, 60 sessions and 438 turns on dev with the LLM
      shopper. **H6 answered positively, and it is the project's first architecture win.**
      V4 **ties V1** on satisfied@1 (0.750 against 0.733, 8-7 paired, p=1.0000), @5 (0.950
      against 0.967, 1-2) and on constraint precision@5 (0.597 against 0.603, -0.007
      [-0.073, +0.060], not separated), while **beating V0** at @1 0.750 against 0.467,
      20-3, p=0.0005. It costs **about half of V1**: 7.7 calls per session against 14.0,
      2,145 tokens against 3,695, mean turn 1,618.7 ms against 3,030.1 ms. The classifier
      routes 47.3% to V0 and 52.7% to V1 for **0.92 ms across all 438 turns**. The win is a
      dividend of D50: the router predicts V0's measured failure (a repeated page on 55.5%
      of turns) rather than guessing at difficulty. Read the mean, not the median, which
      shows only 19% because most turns sit in the V1 branch. D54)
- [x] Settle the tool-selection question D48 opens (done 2026-11-27:
      `experiments/tool_choice_probe.py`. **It is the menu and the prompt, not the model.**
      A stateless 60-turn probe reproduces the session run's tool distribution to 8.3%
      against 8.4%. The floor is 85.7-92.9%, so `qwen3:8b` can make the call and M2's
      architecture results stand as results about architecture. Moving one line up the menu,
      no words changed, takes `search_relevance` from 20.0% to 66.7% of refinement picks;
      rewording takes the refinement rate 8.3% -> 56.7%; a prompt line takes it to 75.0%.
      **D49 stays Proposed**: nothing shows the better distribution *scores* better, and the
      prompt nudge sends 36 of 45 refinements to the ~485x-cost tool (D41). A session run
      decides it. **That run happened on 2026-11-27 and D49 is now Rejected**: the
      distribution moved as predicted and no metric separated, so the menu is unchanged.
      Left as delivered with the outcome noted, rather than rewritten, because M3's own
      lesson was a checklist asserting a decision that had already been superseded)
- [x] **Decision gate: D12, the hosting option**: **deferred to M4** by the owner
      2026-11-27, and **dropped there**. The fact that decided it: `qwen3:8b` is **not**
      available as a serverless pay-per-token model, so a managed endpoint would demonstrate
      a different system from the one measured, and a rented GPU is not this machine's Metal,
      so it could never be a latency demonstration either. Nothing was created and spend on
      it stayed at 0
- [x] Lab-notebook entries as results land (done: entries dated 2026-11-27 cover the tool-choice
      probe, the MAST labelling, the retroactive ceiling lift, the doc verification and its three
      citation errors, V4's result, the D24 replication, and the VLM gate with its three scorer
      faults)

Stretch:
- [x] VLM enrichment as an overnight job on a ~5k subset (carried from M2) (**gated 2026-11-27,
      then deferred by the owner. Nothing is built.** `experiments/vlm_caption_choice.py` over 60
      images: `minicpm-v` clears every bar fixed in advance, at **1.08 s/image (5k in 1.5 h, not
      the 5.6 h assumed), 56% grounded against a 50% floor and 7% invention against a 20% bar**.
      So the item is not killed on capability; the owner parked it on D49's ground, that the
      measured bottleneck is tool *selection* and a second index improves something that is not
      currently losing. **The gate was wrong three times before it could report**: grounding used
      raw substring matching, so a caption naming all four attributes correctly scored 25% and the
      first verdict blamed the models; the prompt asked for colour and heel, which are unscored,
      and never for the height, which is a quarter of the score; and invention treated the
      catalogue as exhaustive when `closure` is multi-valued on 140 of 158 strings, making 20 of
      30 flagged events true features the rows omit. The three bars never moved. D55)
- [x] Confirm D21's STT checkpoint on recorded audio (**this item was already stale when M3
      opened**: recorded audio settled it in M2 as D24, Agreed 2026-11-23. Re-run 2026-11-27
      on the 43 takes as an independent replication, and it reproduces D24 exactly:
      `medium.en`/mps/float16/beam5/vad-on gives **0.888 turn-weighted and 0.888 slot
      agreement at 561 ms p95**, against D24's recorded 0.888. The agreed exact-match bar
      (>= 0.95) is still met by nothing, best 0.767, and is still recorded as a miss rather
      than retuned. The experiment exits non-zero and prints "no configuration met both
      bars", which is the D15 guard working, not a failure)
- [x] Lift the ceiling (done 2026-11-27, and **retroactively**: `eval/precision_report.py`.
      The diagnosis was worse than "too easy" -- `satisfied@5` saturates *and* `success@k`
      **floors** at 0.000 to 0.033, so the two metrics bracket the useful range without
      covering it. Best-turn constraint precision@5 sits between them with headroom at both
      ends and is computable from runs already on disk, so no re-run was needed and nothing
      already recorded was invalidated. **V1 - V0 = +0.140 [+0.060, +0.217], 29-10 paired,
      separated** against 8-0 on satisfied@5. It changed no verdict: D43 still holds, now on
      a metric that could have shown otherwise. D52)

**Blog 2** was an M3 deliverable and is written: seven sections plus a closing. Blog 1 shipped
with M2. Both drafts were kept here until 2026-12-21 and are now held outside the repository,
alongside the technical report.

Out of scope for M3: a second agent framework, any always-on cloud resource.

## Current milestone: M4, results and write-up, complete 2026-12-21 (due Fri 2026-12-11)

Per `docs/plan.md`. The variants are built and measured, so M4 was analysis, the hosting
decision M3 deferred, and the technical report. **All must-haves are closed**: the hosting
gate was dropped rather than decided (D12), and the report is written up outside this
repository.

Must:
- [x] Full evaluation runs as overnight batches, beyond the 20-target dev split
      (done 2026-11-28: 40 held-out targets x 3 seeds = 120 sessions for each of six
      variants, **zero overlap with dev**, bands 13/14/13, 8h05m on Metal, every exit 0,
      zero cloud spend. `eval/runs/heldout-*.json`, one file per variant so an interrupted
      batch loses only the variant in flight)
- [x] Analysis with confidence intervals; tables and charts for H1 to H6
      (done 2026-11-28. Tables: `eval/heldout_report.py`, every comparison with a paired
      bootstrap CI and an exact sign test. Charts: `eval/figures.py`, one figure per
      hypothesis into `docs/report/figures/`, matplotlib added as a dev dependency. **Both
      read the run files at render time rather than quoting prose**, which is D53's standing
      revisit condition. Writing them surfaced two apparatus faults: V4's cost reading 0
      (D59) and V4 excluded from the false-claim detector by a name prefix, whose measured
      rate of 8.6% is the strongest caveat on the router (D60))
- [x] **Decision gate: D12, the hosting option**, deferred from M3 (**dropped 2026-12-21**:
      `qwen3:8b` is not offered as a serverless pay-per-token model, so a managed endpoint
      would demonstrate a different system from the one measured, and a rented GPU is not
      this machine's Metal, so it could never be a latency demonstration either. The replay
      viewer shows any recorded arm turn by turn, on any machine, for nothing (D65). Nothing
      was created and spend on it stayed at 0)
- [x] Technical report outline and first draft (done 2026-11-28:
      `docs/report/technical-report.md`, eight sections plus two appendices, every figure
      and table regenerated from the run files. Section 6 is on the apparatus, which is
      where the count was found not to reconcile and was corrected)
- [x] Lab-notebook entries as results land

Stretch:
- [x] Hosted reference run against a frontier model, inside a 30 USD sub-cap
      (done 2026-11-30, and **it reverses the project's headline negative result**:
      `eval/runs/hosted-sonnet-5-5.json`, 40 held-out targets x 1 seed x V1-full/V2-full/V3
      = 120 sessions with `anthropic/claude-sonnet-5.5` as the thinker through OpenRouter,
      provider pinned, **talker and shopper both still local so exactly one thing moved**.
      **V3 beats V1-full by +0.125 constraint precision@5, 22-6 paired, p=0.0037**, which
      survives Bonferroni over the gate's six tests and is positive in all three bands,
      where the identical comparison on the same 40 sessions locally gives -0.035
      (9-12, p=0.6636). The criterion fixed before the run says D57 is **model-specific**
      and must be restated, so it is (D62). **The win costs 6.1x the money and 4.9x the
      wait** (V3 $5.61 of the $7.03, 7.45 calls a turn against 2.00, 13,767 ms against
      2,808), and it is one metric of three at one seed on an endpoint that **rejects
      `temperature` and refuses to disable reasoning**, so it is a scale boundary shown to
      exist rather than located. The D49/D56 rider is answered both ways: capability moves
      V1-full's `search_relevance` share to 57.1% of refinements from 15.4% with the menu
      untouched, but **V3 still picks it 0 of 238**, so a tool named in the prompt beats a
      better model too. **Spend: $7.03 on the arm plus $1.13 on smokes = $8.16 of the 100
      USD cap, the project's first non-zero spend.** `eval/hosted_report.py` reads the run
      files at render time, as D53 requires.
      **Extended 2026-12-04 into a ladder, and closed.** One hosted point cannot tell
      *needs a frontier model* from *needs a different family* from *one lucky arm*, so two
      intermediate Qwen rungs were run on one pinned endpoint at `temperature=0` with
      reasoning off, which is the local configuration **exactly** and the one axis the
      Sonnet arm missed. V3 minus V1-full on best-turn constraint precision@5 is **monotone**:
      local `qwen3:8b` -0.035 (9-12, p=0.6636), `qwen3-14b` +0.005 (10-8, p=0.8145),
      `qwen3-32b` +0.055 (16-8, p=0.1516), `sonnet-5-5` +0.125 (22-6, **p=0.0037**), with the
      sign flipping between 8B and 14B. **The gate's verdict is unchanged**: only the frontier
      arm separates. Four caveats, all computed by the report rather than written down: the 8B
      row is the *local* arm because the hosted `qwen3-8b` control was never run; the 14b
      arm's V2 rows are near-vacuous at 36 of 40 identical pages; n=40 at one seed; and the
      `qwen3-235b` rung is **abandoned**, having finished V1-full and never started V3, so it
      contributes no row at all. That last one is administrative, not a result: the hosted
      account's credit ran out and was not renewed inside the milestone. **Total spend $9.05
      of the 100 USD cap.** D63 Agreed; figure `h7-scaling.png`)
- [x] Settle D49 with a session run: does the better tool distribution actually score better?
      (done 2026-11-27: **no, and the menu does not change.** 240 sessions on dev, both arms
      differing only in the order of the tool menu. The control reproduces D48 exactly on an
      independent run, 8 of 430 for V1-full and 0 of 431 for V3. Arm B moves V1-full's
      distribution as the probe predicted, `search_relevance` 8 picks to 40 and 22.2% to 58.0%
      of refinements, and **nothing separates on any metric** at flat cost, so **D49 is
      Rejected** by the criterion fixed before the run. On V3 the reorder does not land at all:
      0 of 374 refinements with the tool sitting third, because `RETRIEVAL_PROMPT` names the
      two competitors and uses one in its example. **A tool named in the prompt beats a tool
      moved up the menu**, so D48's zero has two causes and only one is position. D56)
- [x] A held-out split or near-duplicate subset, which would let D40's gate be re-run and
      make V3's k=5 advantage measurable (done 2026-11-28, and **it answered the opposite
      way**: the ceiling lifts, `satisfied@5` spanning 0.592 to 0.817 with no band pinned,
      and **V3 has no k=5 advantage to make measurable**. It is nominally *behind* V1-full
      on all three metrics at 38.9 calls and 10,152 ms a turn. D40's gate was re-run as
      written and **fails again, with nothing at p < 0.05 in either direction**, so M2's
      *not measurable here* caveat is discharged rather than inherited. D57)

Out of scope for M4 unless a result demands it: VLM enrichment (gated and deferred, D55),
a second agent framework, any always-on cloud resource.

If behind schedule, the cut order is in `docs/plan.md` ("Effort check"). The technical report
may slip past Blog 2; the lab notebook and results tables keep it cheap to finish later.

If behind schedule, the cut order is in `docs/plan.md` ("Effort check"). Never cut: V0, V1, one multi-agent variant, the eval harness and the lab notebook.
