# Voice-driven multimodal shoe search

**A controlled comparison of five agent architectures on one task, one catalogue and one
harness.** A shopper describes a shoe out loud, the system retrieves from a 50,066-item
catalogue, and the two of them refine the results turn by turn until the shopper is happy.

The point is not the shoe search. The point is that multi-agent architectures are routinely
recommended for tasks like this one, and the recommendation is usually made without a
controlled comparison against a single agent doing the same work. This repository is that
comparison: a conventional NLU pipeline, a single agent, a talker-reasoner pair, a four-role
specialist team and a router, all built against one interface, given one retrieval mechanism
and one tool menu, and measured through one harness. Everything runs locally and
open-source, apart from a handful of hosted reference runs.

**Status: complete.** All five architectures are built and measured. What the comparison
found is recorded in [`docs/lab-notebook.md`](docs/lab-notebook.md), with the configuration
behind every number; the technical report is produced outside this repository and is not
committed here, though its figures and diagrams are, in `docs/report/figures/`.

This README covers getting the repository running: installing the tooling, fetching the
dataset, building the indexes, and running the demos and the evaluation harness.

## Setup

Seven steps. Step 3 works immediately after cloning; everything from step 4 on needs the
dataset, which cannot be redistributed here.

### 1. Prerequisites

| | | |
|---|---|---|
| **Python 3.12+** | required | the version is pinned in `.python-version` |
| **[uv](https://docs.astral.sh/uv/)** | required | `brew install uv`, or see the uv docs |
| **[Ollama](https://ollama.com/)** | for anything that thinks | the local model server |
| **A GPU-backed PyTorch device** | for embedding and speech | Apple Silicon (MPS) or CUDA. CPU works and is slow |

Disk, measured rather than estimated, and only what each step actually needs:

| | | |
|---|---|---|
| Dataset, catalogue and indexes | **~880 MB** | steps 4 and 5. The two zips are ~430 MB of that and can be deleted once extracted |
| CLIP, Whisper and Kokoro checkpoints | **~3 GB** | steps 5 and 7, downloaded on first use |
| Ollama models | **~14 GB** | step 7 only, and ~7.8 GB of it is the simulated shopper |

Everything here was measured on an Apple Silicon M5 Pro with 24 GB of unified memory. The
runtime working set is 9 to 12 GB, so cap Ollama's loaded models if memory is tight.

### 2. Clone and install

```bash
git clone https://github.com/n-inuguri/voice-shoe-search-mas.git
cd voice-shoe-search-mas
uv sync                       # core dependencies only
```

The optional extras are installed per command with `--extra`, so you only pay for what you
run: `api` (FastAPI and uvicorn), `speech` (faster-whisper, Kokoro, sounddevice) and `dev`
(pytest, ruff).

### 3. Check the checkout before downloading anything

```bash
uv run pytest        # 570 pass, 2 skip: the 2 need the catalogue
uv run ruff check .
```

This needs no dataset, no model weights and no network. If it passes, the checkout is sound
and every failure after this point is an environment problem rather than a code one.

### 4. Get the dataset

[UT Zappos50K](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/) is **academic,
non-commercial use only**, so it is not redistributed here and `data/` is gitignored. See
[`docs/licenses.md`](docs/licenses.md) for the terms this project agreed to.

Download `ut-zap50k-images-square.zip` and `ut-zap50k-data.zip` from that page, then extract
them into exactly this layout, which is what the ingester expects:

```
data/raw/utzap50k/
├── ut-zap50k-images-square.zip
├── ut-zap50k-data.zip
└── extracted/
    ├── ut-zap50k-images-square/     # the image tree
    └── ut-zap50k-data/
        └── meta-data.csv
```

The ingester checks both paths before it starts and names the missing one rather than failing
part-way. Paths are configurable in [`config/default.toml`](config/default.toml) if you want
the data somewhere else.

### 5. Build the catalogue and the indexes

```bash
# Ingest to SQLite: 50,066 items, 249,799 facet values, about 3 s
uv run python -m shoesearch.catalogue.ingest

# Embed and index both checkpoints. About 7 min each on an M5 Pro.
# --bench 512 measures encode speed first; --limit N does a subset.
uv run python -m shoesearch.retrieval.embed --bench 512
uv run python -m shoesearch.retrieval.embed
```

The full suite now passes 572 of 572, because the two catalogue-backed tests can run.

### 6. See it work, without voice or a model

```bash
# V0, V1 and S1 on a scripted conversation against real shoes
uv run python -m shoesearch.demo
uv run python -m shoesearch.demo --variant s1 --model baseline

# Where the time goes: one span per agent, tool and model call
uv run python -m shoesearch.demo --variant v1 --trace
uv run python -m shoesearch.demo --variant v1 --otel   # also to OpenTelemetry
```

### 7. Talk to it

A spoken turn needs the `speech` and `api` extras and a local reasoning model:

```bash
ollama serve &                      # in another terminal
ollama pull qwen3:8b                # ~5 GB, the reasoner
ollama pull qwen3:1.7b              # ~1.4 GB, V2's talker

uv run --extra api --extra speech python -m shoesearch.api
# then open http://127.0.0.1:8000 and hold the button, or hold space
```

Everything is warmed before the port opens: the CLIP text encoder, Whisper, Kokoro and the
Ollama model. That takes about half a minute, and Kokoro is most of it. This matters because
a load inside the first turn is indistinguishable from a slow system; `--no-warm` reproduces
the cold start so you can see the difference.

The browser records with an `AudioWorklet` and posts a WAV, so no audio codec is needed on
either side. A turn comes back as server-sent events carrying the same `Event` objects
the evaluation harness consumes, so what you see on screen is what the numbers are computed
from. End to end it takes about 3.4 to 5.0 s per turn against an 8 s budget.

Running the simulated shopper as well needs one more model, and it is deliberately a
different family from the system's own, so the evaluator and the evaluated do not share
failure modes:

```bash
ollama pull llama3.2-vision:11b     # ~7.8 GB, the simulated shopper
```

It is run as a text model and its vision weights are never invoked.

## Comparing the architectures

`--variant` serves any of the five architectures, so they can be compared by talking to them:

| | |
|---|---|
| `v0` | conventional NLU pipeline, no LLM call at all |
| `v1` | single agent with tools |
| `v2` | talker-reasoner pair (the default: fastest to a visible grid) |
| `v3` | four-role specialist team |
| `v4` | router over V0 and V1 |

Run them on different ports to put them side by side. The convention here is `--port 800N` for
`vN`, so V0 is 8000 and V4 is 8004, which leaves the replay viewer's 8010 clear. Running all
five at once costs about 1.9 GB resident in total rather than five times one, because the
checkpoints are memory-mapped and the pages are shared. What you cannot usefully do is speak
to two at the same moment: Ollama will serve both, but they share one GPU, so each gets a
slice of it and both answer slowly.

V4 is the interesting one to watch: a turn naming attributes comes back in milliseconds, a
turn naming none takes seconds, and `--trace` prints the routing decision.

### Watching the hosted arms, without a hosted model

The model ladder (local `qwen3:8b` to `qwen3-14b` to `qwen3-32b` to `sonnet-5-5`) cannot be
re-run: it ran once against a hosted account that is no longer funded. It does not need to
be. Every turn those arms produced, including the pages they showed, is in the run files, so
the comparison is replayable for nothing:

```bash
uv run --extra api python -m eval.replay_server
# then open http://127.0.0.1:8010
```

Two arms side by side, the same target, the same opening sentence, stepping turn by turn. Each
tile says whether it satisfies the hidden target's constraints, so the page score can be
checked by eye rather than taken on trust, and every score is recomputed from the run file by
the same function the evaluation uses. Needs no GPU, no Ollama and no credit, only the run
files and the catalogue.

The last arm in the list is not a rung of the ladder. It carries **all six architectures**
from the held-out batch, so the same viewer also puts V0 to V4 side by side on one target
with one shopper. The selection lives in the URL, so a particular pairing can be linked
rather than clicked to.

## Reproducing the measurements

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
# family against a V1 that actually thinks. Needs Ollama.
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

Everything prints its baselines next to every number. The reports and figures read the run
files at render time rather than quoting a number from prose, so re-running them after a new
batch is enough to refresh every table and chart. `eval/runs/` is gitignored.


## Where to look

- [`docs/architecture/architecture.md`](docs/architecture/architecture.md): architecture,
  variants, evaluation design and hypotheses, with diagrams in `docs/architecture/diagrams/`
- [`docs/decisions.md`](docs/decisions.md): the decision log, including what was proposed and
  rejected, and why
- [`docs/lab-notebook.md`](docs/lab-notebook.md): dated findings with the config that produced
  each number, negative results included
- [`docs/blog/`](docs/blog/): two posts, the second on what happened when the multi-agent
  result was actually measured
- [`docs/licenses.md`](docs/licenses.md): dataset and model licences, including the hosted
  ones and the gaps in what their terms actually say
- [`docs/plan.md`](docs/plan.md): milestones, and the cut order agreed in advance
- `docs/report/figures/`: the technical report's charts and diagrams, regenerated from the run
  files by `eval/figures.py` and from the Mermaid sources beside them
- `eval/replay.py` and `eval/replay_server.py`: the replay viewer, which re-derives every page
  score from the run files rather than displaying a recorded one
- [`CLAUDE.md`](CLAUDE.md): the brief and working rules this was built under

## Repository layout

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
