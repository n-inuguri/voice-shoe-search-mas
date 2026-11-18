# Plan and deadlines

Assumes part-time effort (about 40 to 60 hours over four weeks), starting Monday 2026-11-16. Dates are proposals and may move.

| Milestone | Due | Deliverables | Done when |
|---|---|---|---|
| M1: baseline retrieval **(complete 2026-11-18, GO)** | Fri 2026-11-20 | **Must:** repo scaffold; UT Zappos50K ingested to SQLite; OpenCLIP and Marqo-FashionCLIP embeddings with FAISS (a 10k-shoe subset first, or a few hundred shoes if time is tight; all 50k only if encode speed allows); text-to-image and image-to-image retrieval; architecture interface with V0 and V1 stubs; first lab-notebook entry. **Stretch (may slip into early M2):** composition strategy S1; eval harness skeleton; tracing | Recall@k for generic versus fashion CLIP is recorded. **Go/no-go check.** |
| M2: voice and a real baseline | Fri 2026-11-27 | faster-whisper STT and open TTS; V1 end to end with push-to-talk and a minimal UI; LLM shopper simulator v1; pilot on 20 dev targets; per-turn latency baselines; VLM enrichment as an overnight job (stretch, see the effort check below). **Blog 1** | A spoken session works end to end and its latency is measured |
| M3: multi-agent variants | Fri 2026-12-04 | V2 talker-reasoner; V3 specialist team; V4 router (stretch); S2 and S3 retrieval strategies; failure labelling begun. **Decision gate:** Azure hosting option (D12); keep or drop variants | V2 and V3 pass the shared harness |
| M4: results and write-up | Fri 2026-12-11 | Full evaluation runs (overnight batches); analysis with confidence intervals; hosted reference run (30 USD cap); Azure demo deployed within budget; technical report outline and first draft | Tables and charts for H1 to H6 exist |
| Buffer and Blog 2 | Fri 2026-12-18 | **Blog 2:** results. Technical report final | |

Blog 1 topic: multi-agent patterns and anti-patterns (sources: Anthropic's Building Effective Agents, Cognition's "Don't Build Multi-Agents", the MAST failure taxonomy, Google's scaling study). It does not depend on the project results, so it can be written early.

## Effort check

Four weeks of part-time effort is about 40 to 60 hours. This plan is aggressive for that budget. If behind, cut in this order, deciding no later than the 2026-12-04 gate:

1. Narrow the catalogue to a few hundred shoes. Embed, enrich and evaluate only those. Choose them deliberately (see the note below).
2. V4 hybrid router
3. VLM enrichment and the caption index (fall back to the dataset's own metadata plus CLIP)
4. The hosted reference run
5. The Azure deployment (record a local demo video instead)
6. Fewer evaluation targets or runs

7. Technical report polish (it may slip after Blog 2; the lab notebook and results tables keep it cheap to finish later)

Never cut: V0, V1, at least one multi-agent variant (V2 or V3), the eval harness, and the lab notebook. Without them there is no study.

Note on narrowing the catalogue: a few hundred shoes make embedding, enrichment and evaluation fast, but an easy catalogue makes every architecture look good and hides the differences between them. Build the subset around clusters of near-duplicates (same category, brand and colour family), keep the 20 dev and 40 held-out targets, and make sure each target has look-alikes in the catalogue.
