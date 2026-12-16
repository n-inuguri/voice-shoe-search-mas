# Architecture: voice-driven interactive shoe search (multi-agent experiments)

Status: draft v0.1, 2026-11-17, amended as decisions landed. Owner: Nagendra. Review: optional at this stage.

This is the design document, kept in step with the build rather than frozen: where the built system diverged, the divergence is marked in place with the decision that caused it. **The five diagrams were redrawn against the code on 2026-12-15** and no longer show anything that was specified and never built. See "Regenerating the diagrams" at the end.

## 1. Purpose and scope

A shopper describes the shoe they want by voice. The system searches a shoe catalogue, shows candidates, and keeps refining from spoken feedback ("same but darker, less chunky") until the shopper is happy.

The product is the vehicle. The real deliverable is an experiment platform that compares a conventional NLU pipeline, a single agent, and several multi-agent architectures on accuracy, latency and cost, with a rigorous evaluation harness. Findings are written up as two blog posts and a technical report.

Non-goals for v1: production hardening, real customer data, carts or payments, streaming speech with barge-in (push-to-talk first), multiple languages.

## 2. System overview

![System components](diagrams/01-system-components.svg)

| Component | Responsibility | Proposed tech | Notes |
|---|---|---|---|
| Catalogue ingest | Load images and metadata into SQLite | Python, SQLite | UT Zappos50K. Check the dataset license first. |
| Image embeddings | One vector per shoe image | Marqo-FashionCLIP (Apache-2.0) and a plain OpenCLIP baseline, via open_clip | L2-normalised; cosine via inner product |
| VLM enrichment | Structured attributes and a short caption for a subset (~5k shoes) | A small open VLM via Ollama | **Never built.** Gated on `minicpm-v` and passed every bar fixed in advance, then deferred by the owner on the ground that the measured bottleneck is tool selection (D55) |
| Caption embeddings | Text vectors for the captions | A small open text-embedding model | **Never built**, because enrichment was deferred. A separate space from CLIP. Never compare raw scores across spaces. |
| Indexes | Nearest-neighbour search | Exact inner product over L2-normalised vectors; numpy matmul by default, FAISS flat where it can be loaded (D16) | 50k x 512 floats is about 100 MB. Exact search costs 0.82 ms, so an approximate index buys nothing at this size |
| Speech to text | Transcribe push-to-talk audio | faster-whisper (model size from a benchmark) | Local and open-source; compare small and medium models |
| Text to speech | Assistant voice and simulated shopper audio | An open TTS model (Kokoro or Piper: verify license and status), or macOS `say` for the first cut | |
| Model router | One entry point for every LLM and VLM call; backend chosen by config | A thin Python module | Emits a trace span per call. Enforces spend caps on hosted backends. |
| Architectures | V0 to V4 behind one interface | Python; LangGraph for the orchestration in V1 to V3 (D13, confirmed 2026-11-19) | See section 4. V0 uses no framework, and neither does V4 (D51). |
| Session state | Turns, shown items, likes and dislikes, preference summary | In memory, persisted to SQLite | |
| Trace store | One span per agent, tool and model call | JSONL or SQLite, OpenTelemetry-style attribute names | Feeds evaluation and failure labelling |
| API and UI | Session API and a results grid with push-to-talk | FastAPI; minimal web UI (decide in M2) | |

### The one interface every architecture implements (sketch)

```python
@dataclass
class Utterance:
    text: str                       # transcript, or text directly in eval
    audio_path: str | None = None   # present only for audio turns

@dataclass
class Speak:        text: str             # assistant speech, sent to TTS
@dataclass
class ShowResults:  item_ids: list[str]   # ranked items for the results grid
@dataclass
class Done:         pass

class Architecture(Protocol):
    name: str
    def respond(self, session: SessionState, utterance: Utterance
                ) -> AsyncIterator[Speak | ShowResults | Done]: ...
```

Streaming events, not a single return value, so the talker-reasoner variant can speak first and show results later. The eval harness and the web UI consume the same stream.

## 3. One turn, and the latency budget

![Turn sequence](diagrams/02-turn-sequence.svg)

The diagram shows V2 (talker-reasoner). Other variants emit the same events in different patterns. V1 emits `Speak` and `ShowResults` together at the end.

Latency reference points, **calibrated in M2 and no longer pass bars** (D30):

- First audio within about 2.5 s of the end of the shopper's speech, for variants with a fast talker.
- Results grid within about 8 s.

These are reported, not enforced. This is a research platform, not a production system, so **accuracy wins over latency** and a variant is never disqualified for being slow: it is published as slower. V1 already costs about 109x V0's time to first result (2,662 ms against 24.5 ms) and is kept, because it is 16.7 points better on satisfied@5. The only remaining ceiling is practical: a turn beyond about 30 s makes a live demo unwatchable, so treat that as a signal to look, not a gate.

Ollama serves overlapping requests, so a fan-out variant genuinely runs concurrently: **1.63x to 1.75x model concurrency** measured on V2 across two 60-session pilots. What it does not get is parallelism, because the models share one GPU. V2's talker takes **211 ms standalone and about 1,700 ms** with the reasoner alongside it, so a fan-out's wall time lands between the maximum of its branches and their sum, and the latency here is still pessimistic against a deployment with a device per model. **Never assert a ratio:** every rollup reports the `model_concurrency` it actually measured, and that is the number to put beside a multi-agent latency claim. Measure end to end regardless: latency stays a headline *result* (H3, H6) even though it is not a constraint. **Amended 2026-12-15:** this previously said Ollama answers one request at a time and that a fan-out's wall time is therefore the sum of its branches. The 2026-11-23 rollup fix, which separated elapsed model time from summed model work, measured otherwise.

## 4. Architecture variants

| ID | Name | How it works | Why it is in the study | Main risk |
|---|---|---|---|---|
| V0 | Conventional pipeline | Intent classifier (rules or a small trained model), slot filling, fixed dialogue policy, retrieval, templated replies | The conventional NLU baseline | Brittle on free-form relative feedback |
| V1 | Single agent with tools | One LLM (qwen3:8b) with tool calling | The baseline any multi-agent design must beat | Slow turns; tool-call errors from a small model |
| V2 | Talker-reasoner | A small fast talker speaks and clarifies; a reasoner runs retrieval and critique in the background | Tests whether it cuts perceived latency without losing accuracy | State sync between the two; two models in memory |
| V3 | Specialist team | Orchestrator plus intent, preference-tracker, retrieval and critic agents | Tests whether specialist roles add accuracy | More calls means more latency and error amplification |
| V4 | Hybrid router | **Amended (D43, D51): a free classifier sends each turn to V0 or V1.** Originally: to V0, or to V2 or V3 | Cost- and latency-aware combination | Router mistakes; added complexity |

V1 to V3 are built on one orchestration framework, LangGraph (D13, confirmed 2026-11-19), so the comparison between them is not confounded by different frameworks. V0 uses none, and **V4 uses none either (D51)**: it makes no model call, holds no orchestration state and has no fan-out, so its whole logic is choosing which already-orchestrated architecture runs. The model router, retrieval tools, tracing and evaluation harness are our own code, so every model call is traced and priced the same way in every variant. Framework overhead is measured separately from model latency.

Wiring of all five variants:

![Variants wiring](diagrams/05-variants-wiring.svg)

### V3 specialist team in detail

![Multi-agent topology](diagrams/04-multi-agent-topology.svg)

Agents do not message each other (centralised orchestration, one level of delegation), which limits the error amplification seen with independent agents in the scaling study cited in the related work. The orchestrator turned out to need no model of its own: it is the LangGraph graph, so the "plans the turn and merges results" job is wiring rather than an agent.

**Amended against the built system, 2026-12-15**, along with the diagram above. Two entries in the original design never existed, and both depended on VLM enrichment, which was gated, passed and then deferred (D55): the intent agent's `describe_image` tool and the retrieval agent's fusion of image and caption ranks. The intent agent itself is **off by default**, the ablation having measured it as free (D38), so **V3 ships with four roles** and the five-role team stays reachable as `V3-full`.

| Agent | Responsibility | Model | Tools | Writes to shared state |
|---|---|---|---|---|
| Orchestrator | The graph: delegation order, budgets, best-so-far fallback | none, and no model call | none | n/a |
| Intent | Intent and slots from the utterance | off by default (D38); a heuristic picks the shoe to refine. qwen3:8b in `V3-full` | none | intent and slots |
| Preference | Tracks likes, dislikes and constraints; writes the preference summary | qwen3:8b | none (state only) | preference summary |
| Retrieval | Picks one tool from the shared menu and runs it | qwen3:8b | search_text, search_similar, search_composed, search_rewritten, search_relevance | candidate list, rejected shoes |
| Critic | Checks candidates against the request; flags false attribute claims | qwen3:8b | get_item_details (read only) | none (returns approve or reject) |
| Talker | Fast spoken reply and clarifying questions, concurrently with the chain | qwen3:1.7b | none | none |

Guardrails: delegation depth 1, at most 2 critic retries per turn, a per-turn time budget with a best-so-far fallback, typed JSON messages between agents, and spend caps on hosted calls.

## 5. Shared latent space and refinement strategies

CLIP-style models place images and text in one embedding space, which gives three retrieval modes from one image index: text to image, image to image, and composed (an image plus a spoken change). A second, separate space holds embeddings of VLM-generated captions.

Refinement strategies to compare. Each builds a query for the one retrieval mechanism above rather than being a retrieval mechanism itself, and each needs a shoe already shown, so none of them can answer an opening turn:

- **S1 embedding composition:** `q = normalize(e_img(base) + alpha * e_txt(feedback))`, with alpha tuned on the dev set.
- **S2 LLM rewrite:** the LLM turns the base item's attributes plus the feedback into a full description, which is embedded and searched text to image.
- **S3 Rocchio-style relevance feedback:** `q' = beta*q + gamma*mean(liked) - delta*mean(disliked)` in embedding space (classic IR relevance feedback).

Fusing results from the image index and the caption index was specified as reciprocal rank fusion (D5), which works on ranks and so avoids calibrating scores across spaces. **It was never built**, and the diagrams no longer show it: its only purpose was fusing in the caption index, which VLM enrichment would have produced, and enrichment was deferred (D55). Text and image embeddings sit in offset regions of the shared space (the modality gap), which is why raw cross-modal scores are not comparable. See the related work.

## 6. Evaluation harness

![Evaluation harness](diagrams/03-eval-harness.svg)

Protocol:

- **Targets:** about 60 shoes, stratified by difficulty (near-duplicate density measured from embedding neighbours). 20 are a dev set for tuning (alpha, thresholds). 40 are held out for reporting.
- **Session:** up to 8 turns. **Amended:** `success@k`, the target itself among the top k, **floors** at 0.000 to 0.033 and cannot separate anything, so the primary metric is `satisfied@k`, whether any shown shoe meets every constraint the target implies, with best-turn constraint precision@5 added later as the one metric that saturates at neither end (D52).
- **Runs:** 3 seeds per (target, architecture). Report means with bootstrap confidence intervals.
- **Shopper simulator:** an LLM from a different model family than the system's LLM (D8). The first utterance is pre-generated and cached. Feedback each turn is conditioned on what was shown. **Amended:** the simulator is `llama3.2-vision:11b` but is driven text-only, from the target's attributes and never its image, and the **TTS-then-STT subset was never built**: the session harness has no audio path, and recognition sensitivity is measured separately on 43 recorded takes in `experiments/`.
- **Metrics:** satisfied@k and success@k; best-turn constraint precision@5; turns to success; time to first response and to results (p50 and p95); model calls, tokens and USD cost per session; rate of false attribute claims (the assistant says something untrue of a shown shoe, judged against ground-truth attributes). Word error rate is reported from the STT experiment rather than from sessions.
- **Scale:** roughly 60 targets x 5 variants x 3 runs is about 900 sessions, which at several seconds per local model call is tens of hours. Start with a 20-target pilot. V0 is nearly free. Run the rest as overnight batches and cache everything cacheable. Revisit the sizes after measuring per-turn latency in M2.
- **Smaller catalogue fallback:** if time is tight, narrow the catalogue to a few hundred shoes. Build it around clusters of near-duplicates (same category, brand and colour family) so retrieval stays hard; a small, easy catalogue makes every architecture look good and hides the differences. Keep the 20 dev and 40 held-out split, and make sure each target has look-alikes in the catalogue.
- **Failure analysis:** label failed sessions with a taxonomy adapted from MAST (see related work).

Threats to validity (to state alongside any results): simulator realism and bias; one catalogue (shoes, studio photos); small local models; embedding models may have seen the public dataset; one laptop; framework overhead in the orchestrated variants.

## 7. Hypotheses

These are hypotheses to test, not claims. Negative results are acceptable.

- **H1:** A fashion-tuned embedding model beats generic OpenCLIP on recall@k for shoe queries.
- **H2:** The composition strategy (S1, S2, S3, or a fusion) changes turns-to-success on relative feedback.
- **H3:** V2 sharply reduces time to first response versus V1 without lowering success@k.
- **H4:** V3 helps on hard targets (many near-duplicates) but not on easy ones, and costs more latency.
- **H5:** A critic reduces the rate of false attribute claims.
- **H6:** V4 gives the best success per second of latency and per unit of compute. **Re-aimed by D43:** the original V4 routed to V2 or V3, whose premise the re-validation refuted -- a router whose expensive branch is not better can only lose. V4 now routes between V0 and V1, the one pair with a measured difference to trade on (+0.267 at k=1, 19 paired wins to 3, p=0.0009, at ~85x the latency; corrected by D53), which is what keeps H6 answerable at all. **Answered, positively, 2026-11-27 (D54):** V4 ties V1 at every k and on both metrics (satisfied@1 0.750 against 0.733, 8-7 paired, p=1.0000; constraint precision@5 -0.007 [-0.073, +0.060], not separated) while beating V0 at @1 0.750 against 0.467, 20-3, p=0.0005, and costs about half of V1: 7.7 calls per session against 14.0 and a mean turn of 1,618.7 ms against 3,030.1 ms. This is the only hypothesis in the project where an architecture beat its comparator on cost without losing accuracy.

## 8. Resource budget

Hardware: Apple Silicon M5 Pro, 24 GB unified memory. These resident-size estimates need benchmarking before you rely on them:

| Model | Estimated memory | Notes |
|---|---|---|
| qwen3:8b | about 5 GB | Check the exact size with `ollama list` |
| Small talker model | 1 to 3 GB | Candidate to benchmark |
| faster-whisper | 1 to 2 GB | Depends on model size |
| CLIP-style encoder | under 1 GB | |
| Small VLM | 4 to 6 GB | Was to be loaded only for enrichment; neither enrichment nor a `describe_image` tool was built (D55) |

Runtime working set is roughly 9 to 12 GB. Cap Ollama's loaded models.

Money: total cap of 100 USD for Azure and any hosted model runs. Local development and evals cost nothing beyond electricity. A hosted reference run on a subset costs about 5 USD on a mini-class model or about 30 USD on a frontier model. The Azure demo is budgeted at 30 to 40 USD, with a 20 USD buffer. These are estimates from third-party price summaries; confirm in the Azure pricing calculator.

## 9. Deployment on Azure (phase 2, after the local version works)

- Containerise the app. Run it on Azure Container Apps with minimum replicas set to 0 so compute scales to zero.
- Models, two options to decide at the Dec 4 gate: (a) pay-per-token managed endpoints (check which open models are offered), or (b) a GPU VM started for hours, not days, and deallocated afterwards (disks keep billing while deallocated).
- Guardrails: one resource group tagged with an expiry date; budget alerts at 50%, 80% and 100% (alerts only, they do not stop spend); low token quotas on model deployments; a Friday check of Cost Analysis; a calendar reminder to delete the resource group after the demo.
- Avoid managed vector search. It bills around the clock even when idle, and 50k vectors fit in memory.

## 10. Open questions for reviewers

1. Do the V3 roles each earn their place, or should some be dropped before building?
2. Is the shopper simulator realistic enough? Should we add a few real human sessions?
3. Are the latency targets realistic for a voice experience?
4. Is UT Zappos50K rich enough, or should a second catalogue be added?
5. Is push-to-talk acceptable for the demo, or is streaming needed?
6. Is the scope realistic for four weeks at two to three hours a day?
7. Which Azure model option (a or b) fits the demo best?

## 11. Related work

- [Fashion IQ: retrieving images by natural language feedback](https://arxiv.org/abs/1905.12794)
- [Agents Thinking Fast and Slow: a Talker-Reasoner architecture](https://arxiv.org/abs/2410.08328)
- [Towards a science of scaling agent systems (Google Research)](https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/)
- [Why Do Multi-Agent LLM Systems Fail? (MAST)](https://arxiv.org/abs/2503.13657)
- [Mind the Gap: the modality gap in contrastive models](https://arxiv.org/abs/2203.02053)
- [Zero-shot composed image retrieval with textual inversion](https://arxiv.org/abs/2303.15247)
- [A survey on composed image retrieval](https://dl.acm.org/doi/10.1145/3723879)
- [Building effective agents (Anthropic)](https://www.anthropic.com/research/building-effective-agents)
- [UT Zappos50K](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/)
- [Marqo-FashionCLIP model page](https://huggingface.co/Marqo/marqo-fashionCLIP/blob/main/README.md)

## Regenerating the diagrams

The Mermaid sources are in `diagrams/*.mmd` (01 system components, 02 turn sequence, 03 evaluation harness, 04 multi-agent topology, 05 variants wiring). They render on GitHub and in VS Code with a Mermaid preview extension. To rebuild the SVG and PNG exports:

```bash
npx -p @mermaid-js/mermaid-cli mmdc -i diagrams/01-system-components.mmd \
  -o diagrams/01-system-components.svg -b white -c diagrams/.mermaid-config.json
npx -p @mermaid-js/mermaid-cli mmdc -i diagrams/01-system-components.mmd \
  -o diagrams/01-system-components.png -b white -s 3 -c diagrams/.mermaid-config.json
```

`diagrams/.mermaid-config.json` is the same theme the technical report's `fig-*` diagrams use, so the two sets look like one system.

**All five were redrawn on 2026-12-15 against the code**, having been drawn on 2026-11-17 against the design. Anything specified and not built is now shown dashed and labelled as such rather than shown as though it exists. The report carries its own as-built companions, which are generated from the same facts but scoped to a reader of the results: `fig-architectures` beside 05, `fig-specialist-team` beside 04, `fig-harness` beside 03 and `fig-modalities` beside 01 and 02. **Changing any claim here means changing both.**
