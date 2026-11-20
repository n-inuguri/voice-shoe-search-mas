# Experiments

Small, self-contained programs that settle a **build question** before the project builds
on the answer: does this dependency do what its docs claim, does our own tooling survive
contact with it, what does it cost.

Each one exists because a decision in [`../docs/decisions.md`](../docs/decisions.md) is
recorded as *Proposed* and should not be relied on until something has been measured. It
runs, prints a verdict, its numbers go into
[`../docs/lab-notebook.md`](../docs/lab-notebook.md), and the decision moves to *Agreed*
or is dropped.

## Not the same thing as `eval/`

Easy to confuse, so worth stating:

| | Measures | Lifetime |
|---|---|---|
| `eval/` | **the system** — V0 to V4, retrieval quality, success@k, latency | Permanent; re-run every milestone |
| `experiments/` | **a build question** — a candidate dependency, our own tooling, overhead | Written once to decide something, kept only while re-running it is useful |

A number that belongs in the technical report comes from `eval/`. A number that decides
whether to adopt a library comes from here.

## Not under `src/`

`pyproject.toml` declares `packages = ["src/shoesearch"]`, so everything under
`src/shoesearch/` ships in the wheel. These would be installed for no reason, and they
import optional extras a normal install does not have. `eval/` sits outside the package
for the same reason.

## Conventions

- **Name a file for what it measures, never for the decision or milestone that prompted
  it.** Decision ids change — D15 was replaced by D17 — and milestones are calendar
  artifacts the code outlives. `langgraph_overhead.py`, not `d13_langgraph.py`. Cite the
  decision in the module docstring, where prose can be corrected, as the rest of the
  codebase does.
- Each file runs on its own and prints a verdict, so a result can be reproduced rather
  than taken on trust.
- A dependency under test goes in the `experiments` optional extra, not in the main
  dependency list, until something outside this directory uses it.
- State the kill criterion in the docstring before running anything, and let the program
  print which side of it the number landed on. **Leave it there when it fails.**
  `whisper_model_choice.py` still prints "no configuration met both bars" on recorded
  audio, next to the evidence that argues for one anyway. Moving a bar once the numbers
  are in is how D15 went wrong.
- **If every configuration fails in the same place, suspect the scorer.** Nine
  configurations missed an identical list of phrases on recorded audio; the fault was a
  normaliser that never expanded contractions, not any model. Synthetic audio had hidden
  it, because the TTS and the STT shared a writing convention that a human speaker does
  not.
- A file here can be deleted once nobody would re-run it. The notebook entry is the
  record; the code is the means of reproducing it.

## Current

| File | Question | Outcome |
|---|---|---|
| `langgraph_overhead.py` | What does LangGraph cost per turn, and can it hide a model call? | +0.80 ms/turn, router chokepoint intact — D13 confirmed |
| `tracing_under_fanout.py` | Does the tracer attribute parents correctly when branches run at once? | No: 1 of 4. Per-branch tracer views fix it — D20 |
| `whisper_model_choice.py` | Which faster-whisper checkpoint can V1 afford to listen with? | On recorded speech, `small.en` on MPS: 175 ms p50, slot agreement 0.866 — **D23**, replacing D21's `medium.en` |
| `record_utterances.py` | Gathers real spoken takes of the same phrases, so the checkpoint is chosen on a voice rather than on Kokoro | Done 2026-11-20, 43 takes. It overturned D21 |

```bash
uv run --extra experiments python experiments/langgraph_overhead.py
uv run --extra experiments python experiments/tracing_under_fanout.py
uv run --extra speech python experiments/whisper_model_choice.py
uv run --extra speech python experiments/record_utterances.py
uv run --extra speech python experiments/whisper_model_choice.py --audio recorded
```

`record_utterances.py` writes to `data/recordings/`, which is gitignored. Those takes
are personal voice data, they never leave the machine, and nothing here uploads them.

`whisper_model_choice.py` uses the `speech` extra rather than `experiments`, because
`src/shoesearch/speech/` is about to import faster-whisper and Kokoro for real. The
convention above applies to dependencies still on trial; these two passed.
