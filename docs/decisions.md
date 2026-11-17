# Decision log

Status values: Agreed (settled by the project owner), Proposed (a recommendation, change freely), Superseded. When a decision changes, edit it here with a date and the reason. Do not diverge silently.

| ID | Decision | Rationale | Status | Revisit when |
|---|---|---|---|---|
| D1 | Problem: voice-driven interactive shoe search (voice to text, intent, catalogue search, response, refine until the shopper is happy) | A multimodal use case that combines speech, language and vision models | Agreed, 2026-11-13 | Scope changes |
| D2 | Local-first and open-source models by default; Azure only for the final demo deployment | Keeps cost low, builds Azure skills at the end | Agreed, 2026-11-13 | Local models prove too weak even for baselines |
| D3 | Total spend cap 100 USD for Azure and any hosted model runs; no cloud resource is created or left running without the owner's approval | Keeps spending predictable and bounded | Agreed, 2026-11-13 | The funding model changes |
| D4 | Catalogue: UT Zappos50K; VLM enrichment on a subset of about 5k shoes. If time is tight, narrow to a few hundred shoes built around near-duplicate clusters | Public, shoe-specific, small enough for a laptop | Proposed | License check fails, or the catalogue lacks the variety the study needs |
| D5 | Embeddings: Marqo-FashionCLIP versus a plain OpenCLIP baseline; a second text index over VLM captions; fusion by reciprocal rank | Gives a free ablation (H1) and avoids cross-space score calibration | Proposed | Recall@k results in M1 |
| D6 | Every architecture implements one streaming interface (`respond` yields `Speak`, `ShowResults`, `Done`) | Lets the same harness and UI run V0 to V4, and lets V2 speak before results arrive | Proposed | A variant cannot fit the interface |
| D7 | Variants: V0 conventional pipeline, V1 single agent, V2 talker-reasoner, V3 specialist team, V4 hybrid router | Tests whether agents earn their place, with the conventional pipeline as the baseline | Proposed | After the M1 baseline, before building V3 |
| D8 | Evaluation by a simulated shopper (different model family from the system) with hidden targets; 20 dev and 40 held-out targets; 3 runs each | Objective ground truth, repeatable, cheap | Proposed | Per-turn latency measurements in M2 |
| D9 | Push-to-talk, turn-based voice first; streaming and barge-in are stretch goals | Keeps the scope achievable in four weeks of part-time effort | Proposed | Ahead of schedule at M3 |
| D10 | Tracing from day one: one span per agent, tool and model call | Needed for latency results and failure analysis | Proposed | Never |
| D11 | Python 3.12 or newer, uv, pytest, FastAPI; a single model router for all LLM and VLM calls | Simple, fast tooling, and one place to enforce spend caps and tracing | Proposed | |
| D12 | Azure model hosting option (managed endpoints versus on-demand GPU VM) | Cost and demo risk differ | Open | Decision gate on 2026-12-04 |
| D13 | Use LangGraph for orchestration in V1 to V4 (one framework for every agent variant, so the comparison stays fair). Keep V0, the model router, retrieval tools, tracing and the eval harness framework-free. CrewAI is not used | LangGraph is a low-level graph and state library: explicit state, streaming, and control over every prompt and model call. CrewAI is role-based and more opinionated, which hides prompts and calls and makes latency and cost harder to attribute. Hand-rolling orchestration costs scarce time | Proposed. Confirm after a half-day spike at the start of M2 (version, license, Ollama streaming, tracing hooks) | Spike fails, or framework overhead shows up in latency measurements |
