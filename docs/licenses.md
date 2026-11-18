# Licenses and terms

Verify each item against its own page before downloading or publishing anything derived from it. "Stated" means what a page said when checked, not legal advice.

| Item | Type | License or terms | Source | Verified on | Notes |
|---|---|---|---|---|---|
| UT Zappos50K | Dataset | Stated: "This dataset is for academic, non-commercial use only." Both image archives are additionally marked ACADEMIC USE ONLY | https://vision.cs.utexas.edu/projects/finegrained/utzap50k/ | 2026-11-17 | Scope of use agreed in D14: local build, internal Azure demo, non-commercial write-ups. Images are never committed and are not reproduced in published write-ups |
| Marqo-FashionCLIP | Model | Apache-2.0 (stated on its model page) | https://huggingface.co/Marqo/marqo-fashionCLIP | 2026-11-17 | Fine-tuned from open_clip `ViT-B-16` / `laion2b_s34b_b88k`, per its model card. Load as `hf-hub:Marqo/marqo-fashionCLIP`. Repo totals 3.72 GB (duplicate weights + ONNX); fetch only `open_clip_model.safetensors`, 599 MB |
| OpenCLIP baseline weights | Model | MIT (stated on the model page) | https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K | 2026-11-17 | The checkpoint Marqo fine-tuned from, chosen so H1 is not confounded by the backbone (D5). 599 MB for the safetensors; the whole repo is 1.2 GB because it also ships a `.bin` |
| open_clip (`open-clip-torch`) | Software | MIT (PyPI `license` field and the `License :: OSI Approved :: MIT License` classifier; upstream LICENSE is the matching MIT text) | https://github.com/mlfoundations/open_clip | 2026-11-18 | Version 4.2.2 installed. Loads both checkpoints and does all encoding |
| opentelemetry-api / opentelemetry-sdk | Software | Apache-2.0 (PyPI `license_expression`, and the upstream LICENSE file) | https://github.com/open-telemetry/opentelemetry-python | 2026-11-18 | Version 1.45.2, pulled in with `opentelemetry-semantic-conventions` 0.66b2. 197 KB of wheels, well under the ask-first threshold. Used as an export sink only; the trace itself is our own (D19) |
| faiss-cpu | Software | MIT (PyPI `license` field; upstream LICENSE is the MIT text, Copyright Facebook, Inc.) | https://github.com/facebookresearch/faiss | 2026-11-18 | Version 1.16.0 installed. Indexes are built with it, but search defaults to exact numpy: faiss and torch cannot share a process here (D16) |
| faster-whisper and Whisper weights | Software and model | To verify | | | M2 |
| Open TTS model (Kokoro or Piper) | Model | To verify | | | M2. Also check current status of the project |
| qwen3:8b | Model | To verify | | | M2, when Ollama is first used |
| Small VLM (Qwen3-VL or Gemma 4) | Model | To verify | | | M3. Choose after benchmarking |

Standard permissive infrastructure not itemised above: numpy (BSD-3-Clause), pillow (MIT-CMU), scipy (BSD-3-Clause), tqdm (MPL-2.0 and MIT), pytest and ruff (MIT), hatchling (MIT). PyTorch 2.15.0 is BSD-3-Clause. None of these load or redistribute model weights or data, which is what the licence constraint exists to govern.
