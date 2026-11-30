# voice-shoe-search-mas

A voice-driven, multimodal shoe-search assistant, built as an experiment platform for comparing a conventional NLU pipeline, a single agent and several multi-agent architectures. Local-first and open-source; Azure only for the final demo.

**Status: M1 (baseline retrieval) complete, stretch items included.** The catalogue is ingested, both CLIP checkpoints are embedded and indexed, text-to-image and image-to-image retrieval work, the shared architecture interface is in place with V0 and V1 stubs, S1 composed retrieval is measured, the evaluation harness runs full sessions against hidden targets, and every agent, tool and model call emits a trace span. Voice, VLM enrichment and the multi-agent variants are M2 and later.

## What M1 found

- **Retrieval finds the right *kind* of shoe reliably.** On natural-language queries, attribute precision@10 is about 20x chance: category 1.00, gender 0.93, sub-category 0.90.
- **It cannot single out one specific shoe, and that is the catalogue, not the retrieval.** A median of 125 shoes satisfy a four-attribute description equally well, so a perfect attribute matcher tops out at recall@50 = 0.504.
- **Conversational refinement is therefore the mechanism, and it works.** S1 embedding composition roughly doubles both baselines on a held-out set of single-attribute changes, from a 0.26 ms vector operation and no LLM call.
- **A fashion-tuned encoder is not yet shown to beat a generic one.** Marqo-FashionCLIP leads its matched OpenCLIP baseline on most numbers, but every confidence interval overlaps.

Full numbers, including the negative results and two corrected mistakes in the evaluation itself, are in [`docs/lab-notebook.md`](docs/lab-notebook.md).

## Running it

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/), and an Apple Silicon Mac (or any machine with a PyTorch device; the measurements here are from an M5 Pro).

```bash
uv sync
uv run pytest          # 269 tests, no model weights or dataset needed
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
That takes about half a minute, and Kokoro is most of it. `--variant v0` runs the
conventional pipeline instead, with no LLM at all; `--no-warm` reproduces the cold start.

The browser records with an `AudioWorklet` and posts a WAV, so no audio codec is needed on
either side (D27). A turn comes back as server-sent events carrying the same `Event` objects
the evaluation harness consumes, so what you see on screen is what the numbers are computed
from. End to end it takes about 3.4 to 5.0 s per turn against an 8 s budget.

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
```

Both print their baselines next to every number, because none of these figures can be read without them. `eval/runs/` is gitignored.

## Where to look

- `CLAUDE.md`: project brief and working rules for Claude Code sessions
- `docs/architecture/architecture.md`: architecture, variants, evaluation design, hypotheses (diagrams in `docs/architecture/diagrams/`)
- `docs/decisions.md`: decision log, including what is still only proposed
- `docs/plan.md`: milestones and deadlines
- `docs/lab-notebook.md`: dated findings, which feed the blog posts and the technical report
- `docs/report/technical-report.md`: the technical report, with figures regenerated from
  the run files by `eval/figures.py`
- `docs/licenses.md`: dataset and model licenses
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
- **S1 composition is measured, but no architecture can call it yet.** `ComposedSearcher` is exercised by the alpha sweep and the demo; `search_composed`, which the architecture lists among the shared tools, is not built. Composing needs a *base* item, and nothing yet resolves "those" or "the third one" to an item id, so `SessionState.liked` and `preference_summary` are declared and unwritten. V0 does refine across turns, but by accumulating slots (D18), not by composing vectors. Both wait on the M2 LLM shopper, which is the first thing that will say "that one, but in suede"; wiring S1 before then would ship a path the harness never exercises.
- ~~**The STT checkpoint was chosen on synthetic speech.**~~ **Settled on recorded audio (D24), after the measurement was wrong twice.** The checkpoint is faster-whisper `medium.en` on Metal with `beam_size=5`: 533 ms p50, 0.888 turn-weighted exact. Getting there took two corrections, both in the experiment rather than the model. The scorer never expanded contractions, so "I'm" transcribed as "I am" counted as two word errors on a third of all turns, concealed by synthetic speech, because Kokoro writes contractions back exactly as it speaks them. And accuracy was scored with **VAD off** while `vad_filter=True` has been mandatory since D21; VAD trims audio before the encoder sees it, so it changes transcripts, and the checkpoint ranking reversed once the measurement matched what the system runs. **The agreed accuracy bar is still met by nothing** (best 0.888 against 0.95); that miss is recorded and still printed rather than retuned. The failure mode to watch is `medium.en` hearing "knee high for women" as "knee high for men", a confident, well-formed query over the wrong half of the catalogue. Caveat on all of it: one speaker, one room, one microphone.
- ~~**V0 drops slots the shopper clearly stated.**~~ **Fixed (D25).** `extract_slots` stripped punctuation from the shopper's words but the vocabulary index only lower-cased the catalogue's, so nine real values ("Mid-Calf", "Pull-on", "Slip-On", "T-Strap", "Full-grain leather") could never match anything. "with a slip-on" is 17 of the scripted shopper's 179 turns and produced no closure at all; the total was 31 turns (17.3%) **with a perfect transcript**. It stayed hidden because every measurement compared V0 against V0. Both sides now go through one `slot_key()`. Fuzzy and phonetic slot matching were measured as the alternative and **rejected**: once the matcher was fixed, approximate matching added only +0.022 against a +0.05 bar.
- ~~**V0 does not arbitrate between slot tables.**~~ **Fixed (D25).** "with a lace up" filled `closure: Lace up` *and* `material: Lace` from the same two words, so V0 searched for a material nobody named, on 16 of the scripted shopper's 179 turns. A match now claims its word span. Exactly seven such collisions exist in the vocabulary and four of them are correct, because "Boat Shoes", "Crib Shoes", "Sneakers and Athletic Shoes" and "Prewalker Boots" each contain their own category, so the exception is decided by consulting the catalogue's own hierarchy rather than by hard-coding names. **V0's false claims on clean queries fell from 4.5% to 0.0%.**
- **Two sub-category names are ordinary adjectives, and nothing notices the contradiction.** `Flat` and `Athletic` are real sub-categories filed under *Sandals*, so "flat ballet shoes for women" yields `category: Shoes` with `sub_category: Flat`, a combination no item can satisfy. It is now detectable, because the sub-category/category hierarchy is loaded, but nothing acts on it. 2 of 30 handwritten queries. Found 2026-11-20, not fixed.
- ~~**Both sides of the comparison were fake.**~~ **Fixed (D26, D28).** V1 thinks with `qwen3:8b` and the simulated shopper is `llama3.2-vision:11b`, a different model family, so a V0-versus-V1 number can now mean something. Two things to keep saying anyway. The LLM shopper is *more natural* than the script, not natural: it still works from a list of attributes it was handed, and only recorded voice settles a question about real speech. And **the reveal budget binds before the turn budget**, since a target is described by at most five attributes, so the shopper runs out of new things to say in three or four turns and 4 of 6 smoke sessions ended there rather than at the 8-turn cap. Read "turns to satisfied" with that in mind. The scripted shopper and the fake LLM remain the defaults, because they are what runs free and deterministically on every commit.
- **Measuring the system was being charged to the system.** The simulated shopper's thinking happens inside the session span but between turn spans, so the tracer billed it as orchestration overhead: V0, a pipeline that makes no model call at all, was reported at 8.8 s of overhead per session against 392 ms of actual work. The remedy already existed for the encoder warm-up, which is to subtract what the system did not spend, and now extends to an `eval.apparatus` span attribute, counted at the outermost span so a nested model call is not subtracted twice. V0 now reads 1.7 ms. Found and fixed 2026-11-20.
- Speech bypasses the model router (D22), diverging from the "every model call goes through the router" working rule. Audio has no prompt and no tokens to count, so `stt.transcribe` and `tts.speak` emit MODEL-kind spans directly instead; they are attributed as model time, not as orchestration overhead. A hosted speech backend would have to rejoin the router, because then it would be billable.
- Tracing depends on the OpenTelemetry SDK, which diverges from the "tracing stays framework-free" working rule (D19). Our own tracer is the source of truth and the JSONL sink has no OTel dependency; OTel is an export sink.
