# voice-shoe-search-mas

A voice-driven, multimodal shoe-search assistant, built as an experiment platform for comparing a conventional NLU pipeline, a single agent and several multi-agent architectures. Local-first and open-source; Azure only for the final demo.

**Status: M4 (results and write-up), in progress.** All five architectures are built, measured
on a held-out split and written up. Voice works end to end, an LLM-simulated shopper runs
conversations overnight, and the comparison is done. What is left is one hosting decision and
the final draft of the report.

## What this found

- **The single agent beats the conventional pipeline decisively.** V1 exceeds V0 by **+0.258
  satisfied@1** (33-2 paired, p < 0.0001) on 40 held-out targets, and costs roughly 85x the
  latency to do it.
- **No multi-agent variant beats the single agent at this model scale.** The pass bar was
  fixed in writing before any variant was built. It failed on the development split and
  failed again on held-out, with **nothing reaching p < 0.05 in either direction**.
- **That qualifier is load-bearing, and it was measured rather than conceded.** Swap only the
  agents' reasoning model for a frontier one, holding the split, targets, seed, tool menu,
  talker and simulated shopper fixed, and the gate **reverses**: the specialist team beats the
  single agent by **+0.125 constraint precision@5** (22-6 paired, p = 0.0037), where the same
  comparison on the same sessions locally gives -0.035. A ladder of hosted models then orders
  the boundary for about $0.20: **-0.035 at 8B, +0.005 at 14B, +0.055 at 32B, +0.125 at the
  frontier arm**, monotone, with only the top arm separating.
- **The one architecture that earned its place is a router, and it came out of failure
  analysis rather than architecture.** V4 matches the single agent's accuracy at 65% of its
  latency and 55% of its model calls, because its classifier predicts the cheap pipeline's
  *measured* failure mode (a byte-identical result page on 55.5% of turns) instead of guessing
  at difficulty. The decision is a vocabulary lookup costing 0.92 ms across 438 turns.
- **The agents' tool selection is governed by presentation, not capability.** Moving one line
  up the menu takes a retrieval strategy from 22% to 58% of refinement choices, and a tool
  named in the prompt beats a tool moved up the menu, beats a reordered menu, and beats a
  better model. Changing the distribution changed no score.
- **The instrument was wrong far more often than the system.** 22 defects in the measurement
  apparatus against **one** genuine product bug, each recorded with the wrong conclusion it
  would have produced. Several were caught only because a number looked surprising.

Cloud spend to date: **$9.05 against a self-imposed $100 cap**, all of it on hosted reference
runs. Everything else runs locally on one laptop.

Full numbers with configurations are in [`docs/lab-notebook.md`](docs/lab-notebook.md). The
technical report is written up outside this repository and is not committed here; its figures
and diagrams are, in `docs/report/figures/`.

<details>
<summary>What the earlier milestones found (M1 retrieval baseline)</summary>

- **Retrieval finds the right *kind* of shoe reliably.** On natural-language queries, attribute precision@10 is about 20x chance: category 1.00, gender 0.93, sub-category 0.90.
- **It cannot single out one specific shoe, and that is the catalogue, not the retrieval.** A median of 125 shoes satisfy a four-attribute description equally well, so a perfect attribute matcher tops out at recall@50 = 0.504. This is why conversational refinement is the mechanism the project rests on rather than a feature on top of it.
- **Refinement works.** S1 embedding composition roughly doubles both baselines on a held-out set of single-attribute changes, from a 0.26 ms vector operation and no LLM call.
- **A fashion-tuned encoder is not shown to beat a generic one.** Marqo-FashionCLIP leads its matched OpenCLIP baseline on most numbers, but every confidence interval overlaps.

</details>

## Running it

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/), and an Apple Silicon Mac (or any machine with a PyTorch device; the measurements here are from an M5 Pro).

```bash
uv sync
uv run pytest          # 557 tests in ~3 s, no model weights or dataset needed
uv run ruff check .
```

Everything below needs the dataset. It is **not** in this repo: [UT Zappos50K](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/) is academic, non-commercial use only (see [`docs/licenses.md`](docs/licenses.md) and D14). Download `ut-zap50k-images-square.zip` and `ut-zap50k-data.zip` yourself into `data/`.

```bash
# 1. Ingest to SQLite: 50,066 items, 249,799 facet values, about 3 s
uv run python -m shoesearch.catalogue.ingest

# 2. Embed and index. About 7 min per checkpoint on an M5 Pro; --bench 512
#    measures encode speed first, --limit N does a subset
uv run python -m shoesearch.retrieval.embed --bench 512
uv run python -m shoesearch.retrieval.embed

# 3. See it work on real shoes: V0, V1 and S1 on a scripted conversation
uv run python -m shoesearch.demo
uv run python -m shoesearch.demo --variant s1 --model baseline

# 4. See where the time goes: one span per agent, tool and model call
uv run python -m shoesearch.demo --variant v1 --trace
uv run python -m shoesearch.demo --variant v1 --otel   # also to OpenTelemetry
```

### Talking to it

A spoken turn needs the `speech` and `api` extras, and a local model:

```bash
ollama serve &            # in another terminal
ollama pull qwen3:8b      # about 5 GB (D26)

uv run --extra api --extra speech python -m shoesearch.api
# then open http://127.0.0.1:8000 and hold the button, or hold space
```

Everything is warmed before the port opens: the CLIP text encoder, Whisper, Kokoro and the
Ollama model. This matters because a load inside the first turn is indistinguishable from a slow system.
That takes about half a minute, and Kokoro is most of it. `--no-warm` reproduces the cold start.

`--variant` serves any of the five architectures, so they can be compared by talking to them:

| | |
|---|---|
| `v0` | conventional NLU pipeline, no LLM call at all |
| `v1` | single agent with tools |
| `v2` | talker-reasoner pair (the default: fastest to a visible grid) |
| `v3` | five-role specialist team |
| `v4` | router over V0 and V1, the one variant that beat its comparator on cost |

Run them on different ports to put them side by side. The convention here is `--port 800N` for
`vN`, so V0 is 8000 and V4 is 8004, which leaves the replay viewer's 8010 clear. Running all
five at once costs about 1.9 GB resident in total rather than five times one, because the
checkpoints are memory-mapped and the pages are shared. What you cannot do is speak to two at
the same moment, since Ollama answers one request at a time.

V4 is the interesting one to watch: a turn naming attributes comes back in milliseconds, a
turn naming none takes seconds, and `--trace` prints the routing decision.

The browser records with an `AudioWorklet` and posts a WAV, so no audio codec is needed on
either side (D27). A turn comes back as server-sent events carrying the same `Event` objects
the evaluation harness consumes, so what you see on screen is what the numbers are computed
from. End to end it takes about 3.4 to 5.0 s per turn against an 8 s budget.

### Watching the hosted arms, without a hosted model

The model ladder (local `qwen3:8b` to `qwen3-14b` to `qwen3-32b` to `sonnet-5-5`) cannot be
re-run: it was paid for once and the account's balance is spent. It does not need to be. Every
turn those arms produced, including the pages they showed, is in the run files, so the
comparison is replayable for nothing:

```bash
uv run --extra api python -m eval.replay_server
# then open http://127.0.0.1:8010
```

Two arms side by side, the same target, the same opening sentence, stepping turn by turn. Each
tile says whether it satisfies the hidden target's constraints, so the page score can be
checked by eye rather than taken on trust, and every score is recomputed from the run file by
the same function the gate uses (D53, D65). Needs no GPU, no Ollama and no credit, only the
run files and the catalogue.

The last arm in the list is not a rung of the ladder. It carries **all six architectures**
from the held-out batch, so the same viewer answers the other question this project gets
asked: not what a bigger thinker buys, but what V0 to V4 each do with the same target and the
same shopper.

The clearest example is `7821565-301558` with V3 on both sides. The frontier thinker climbs
0.2, 0.4, 0.4, 0.6, 0.8, 1.000 across six turns; the local one wanders 0.2, 0.0, 0.2, 0.2,
0.2, 0.4. **What a bigger model buys the specialist team is not a better first page -- turn 1
is 0.2 on both -- it is convergence.** `satisfied@5` says "yes" for both arms on that target
while the pages are 1.000 and 0.400, which is why the report moved to constraint precision
(D52). The selection lives in the URL, so a walk-through can be linked rather than clicked.

### Reproducing the measurements

```bash
# M1 go/no-go: recall@k and attribute precision, both checkpoints, both query
# sets, against chance and the oracle ceiling. About 4 min.
uv run python eval/recall_benchmark.py --queries 2000 --out eval/runs/m1-gonogo.json

# S1 alpha sweep: tuned on a dev split, reported once on held-out. About 3 min.
uv run python eval/alpha_sweep.py --pairs 400 --out eval/runs/s1-alpha.json

# Evaluation harness: full sessions against hidden targets, banded by
# near-duplicate density. Targets are fixed in eval/targets.json.
uv run python eval/run_harness.py --split dev

# The same, with both halves real: an LLM shopper from a different model
# family (D8/D28) against a V1 that actually thinks (D26). Needs Ollama.
# --limit makes a smoke run; drop it for the real thing.
uv run python eval/run_harness.py --split dev --limit 3 \
    --shopper llm --agent-backend ollama

# The held-out batch behind the results above: 40 targets x 3 seeds, one
# invocation per variant so an interrupted batch loses only the variant in
# flight. About 8 hours on Apple Silicon.
uv run python eval/run_harness.py --variants V1 --shopper llm \
    --agent-backend ollama --split held_out --seeds 3 --menu shipped \
    --out eval/runs/heldout-V1.json

# Every table and figure, re-derived from the run files rather than retyped.
uv run python eval/heldout_report.py     # the main comparison
uv run python eval/hosted_report.py      # the hosted arms and the scaling ladder
uv run python eval/failure_labels.py eval/runs/heldout-*.json
uv run python eval/figures.py            # into docs/report/figures/
```

Everything prints its baselines next to every number, because none of these figures can be read without them. `eval/runs/` is gitignored.

The reports and figures read the run files **at render time** and never quote a number from
prose. That rule exists because three published figures were each correct where they were
measured and wrong where they were quoted; re-deriving at write-up time is the only defence
that held.

## Where to look

- `CLAUDE.md`: project brief and working rules for Claude Code sessions
- `docs/architecture/architecture.md`: architecture, variants, evaluation design, hypotheses (diagrams in `docs/architecture/diagrams/`)
- `docs/decisions.md`: decision log, including what is still only proposed
- `docs/plan.md`: milestones and deadlines
- `docs/lab-notebook.md`: dated findings, which feed the blog posts and the technical report
- `docs/report/figures/`: the technical report's charts and diagrams, regenerated from the
  run files by `eval/figures.py` and from the Mermaid sources beside them. The report itself
  is not committed
- `docs/blog/`: two posts, the second on what happened when the multi-agent result was measured
- `docs/licenses.md`: dataset and model licenses, including the hosted ones and the gaps in
  what their terms actually say
- `eval/replay.py` and `eval/replay_server.py`: the replay viewer, which re-derives every
  page score from the run files rather than displaying a recorded one
- `docs/claude-code-kickoff.md`: the prompt that started the first build session

## Planned layout

Directories appear as the milestones reach them.

```
src/shoesearch/   catalogue/  retrieval/  speech/  agents/  llm/  api/  tracing/
web/              minimal UI
eval/             simulator, harness, metrics, analysis   (eval/runs is gitignored)
experiments/      settle a build question before building on it (not system evaluation)
data/             gitignored: datasets, indexes, caches
docs/             architecture/, blog/, report/, decisions.md, plan.md, licenses.md,
                  lab-notebook.md
tests/
```

## Known gaps

- The go/no-go pass bar agreed in D15 was miscalibrated: its recall target sat above what a perfect attribute matcher could score. The miss is recorded rather than quietly moved, and D17 is the agreed replacement.
- FAISS and PyTorch cannot share a process on this machine, so exact numpy search is the default (D16). Rankings are identical; the cost is 0.26 ms per search.
- V0's remaining weakness is deliberate and is the point of the comparison: relative feedback naming no attribute ("same but less chunky") leaves its query unchanged, because no slot matched. Slot persistence itself was fixed in D18.
- ~~**The first search of a process costs about 5 s**~~ **Fixed.** The CLIP text encoder loads lazily on first use, which put 5,880 ms inside the first `tool.search_text` against 7-8 ms for every later one. Anything serving a turn now calls `tools.warm()` at startup, so the first search costs 22.8 ms and the load appears as its own `encoder.warm` span outside every turn. `--no-warm` reproduces the old behaviour for comparison. A residual ~15 ms on the first search (22.8 ms against 7.7 ms steady) is first touch of the 100 MB vector array and is not worth chasing against an 8 s budget.
- ~~**S1 composition is measured, but no architecture can call it yet.**~~ **Built in M2.** `search_composed` is on every agent's menu, and the finding that came out of it is behavioural rather than scored: given the identical menu, V3's retrieval specialist composes on **83%** of turns and V1 on **0.9%**. Narrowing an agent's job changes what it reaches for, and no accuracy number shows this. Two further retrieval strategies were built on the same path, S2 (LLM rewrite) and S3 (Rocchio relevance feedback), and **S3 is the best of the three offline and was chosen 0 times in 431 turns by V3**. That is the tool-selection wall, not a retrieval wall: no further strategy gets built until an agent can be shown to choose the right one.
- ~~**The STT checkpoint was chosen on synthetic speech.**~~ **Settled on recorded audio (D24), after the measurement was wrong twice.** The checkpoint is faster-whisper `medium.en` on Metal with `beam_size=5`: 533 ms p50, 0.888 turn-weighted exact. Getting there took two corrections, both in the experiment rather than the model. The scorer never expanded contractions, so "I'm" transcribed as "I am" counted as two word errors on a third of all turns, concealed by synthetic speech, because Kokoro writes contractions back exactly as it speaks them. And accuracy was scored with **VAD off** while `vad_filter=True` has been mandatory since D21; VAD trims audio before the encoder sees it, so it changes transcripts, and the checkpoint ranking reversed once the measurement matched what the system runs. **The agreed accuracy bar is still met by nothing** (best 0.888 against 0.95); that miss is recorded and still printed rather than retuned. The failure mode to watch is `medium.en` hearing "knee high for women" as "knee high for men", a confident, well-formed query over the wrong half of the catalogue. Caveat on all of it: one speaker, one room, one microphone.
- ~~**V0 drops slots the shopper clearly stated.**~~ **Fixed (D25).** `extract_slots` stripped punctuation from the shopper's words but the vocabulary index only lower-cased the catalogue's, so nine real values ("Mid-Calf", "Pull-on", "Slip-On", "T-Strap", "Full-grain leather") could never match anything. "with a slip-on" is 17 of the scripted shopper's 179 turns and produced no closure at all; the total was 31 turns (17.3%) **with a perfect transcript**. It stayed hidden because every measurement compared V0 against V0. Both sides now go through one `slot_key()`. Fuzzy and phonetic slot matching were measured as the alternative and **rejected**: once the matcher was fixed, approximate matching added only +0.022 against a +0.05 bar.
- ~~**V0 does not arbitrate between slot tables.**~~ **Fixed (D25).** "with a lace up" filled `closure: Lace up` *and* `material: Lace` from the same two words, so V0 searched for a material nobody named, on 16 of the scripted shopper's 179 turns. A match now claims its word span. Exactly seven such collisions exist in the vocabulary and four of them are correct, because "Boat Shoes", "Crib Shoes", "Sneakers and Athletic Shoes" and "Prewalker Boots" each contain their own category, so the exception is decided by consulting the catalogue's own hierarchy rather than by hard-coding names. **V0's false claims on clean queries fell from 4.5% to 0.0%.**
- **Two sub-category names are ordinary adjectives, and nothing notices the contradiction.** `Flat` and `Athletic` are real sub-categories filed under *Sandals*, so "flat ballet shoes for women" yields `category: Shoes` with `sub_category: Flat`, a combination no item can satisfy. It is now detectable, because the sub-category/category hierarchy is loaded, but nothing acts on it. 2 of 30 handwritten queries. Found 2026-11-20, not fixed.
- ~~**Both sides of the comparison were fake.**~~ **Fixed (D26, D28).** V1 thinks with `qwen3:8b` and the simulated shopper is `llama3.2-vision:11b`, a different model family, so a V0-versus-V1 number can now mean something. Two things to keep saying anyway. The LLM shopper is *more natural* than the script, not natural: it still works from a list of attributes it was handed, and only recorded voice settles a question about real speech. And **the reveal budget binds before the turn budget**, since a target is described by at most five attributes, so the shopper runs out of new things to say in three or four turns and 4 of 6 smoke sessions ended there rather than at the 8-turn cap. Read "turns to satisfied" with that in mind. The scripted shopper and the fake LLM remain the defaults, because they are what runs free and deterministically on every commit.
- **Measuring the system was being charged to the system.** The simulated shopper's thinking happens inside the session span but between turn spans, so the tracer billed it as orchestration overhead: V0, a pipeline that makes no model call at all, was reported at 8.8 s of overhead per session against 392 ms of actual work. The remedy already existed for the encoder warm-up, which is to subtract what the system did not spend, and now extends to an `eval.apparatus` span attribute, counted at the outermost span so a nested model call is not subtracted twice. V0 now reads 1.7 ms. Found and fixed 2026-11-20.
- Speech bypasses the model router (D22), diverging from the "every model call goes through the router" working rule. Audio has no prompt and no tokens to count, so `stt.transcribe` and `tts.speak` emit MODEL-kind spans directly instead; they are attributed as model time, not as orchestration overhead. A hosted speech backend would have to rejoin the router, because then it would be billable.
- Tracing depends on the OpenTelemetry SDK, which diverges from the "tracing stays framework-free" working rule (D19). Our own tracer is the source of truth and the JSONL sink has no OTel dependency; OTel is an export sink.
- **Specified and never built: reciprocal-rank fusion of the image and caption indexes (D5).** Its only purpose was fusing in a caption index that VLM enrichment would have produced, and enrichment was gated, passed on capability, and then deferred: the measured bottleneck is tool *selection*, so a second index improves something that is not currently losing. Recorded here because the architecture document still specifies both.
- **The scaling ladder is three points and is missing its control.** The hosted replication arm, whose only job was to show that a hosted 8B rung reproduces the local 8B numbers, was never run, so the curve's bottom point differs in serving stack as well as in size. Its top rung was abandoned part-way when the hosted account ran out of credit. A monotone ordering over three points inside one model family is suggestive and is not a trend, and the report says so rather than smoothing it.
- **Everything is one catalogue, one domain, one machine, one operator and no blinding.** Shoes, studio photography, one attribute schema, analysis choices made by the same person who built the system. Gates fixed in writing before the numbers existed mitigate the last of these and do not remove it.
