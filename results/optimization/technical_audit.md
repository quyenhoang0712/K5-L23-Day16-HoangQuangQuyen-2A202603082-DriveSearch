# Phase 4.3 technical audit · 30 November 2026

**The OpenAI ViT-B/32 checkpoint expects QuickGELU in both towers.** The historical OpenCLIP run used GELU. Both architectures load the same tensors because activation functions have no learned weights. The OpenAI reference uses `x × sigmoid(1.702 × x)` in its transformer MLPs. OpenCLIP 2.32.0 marks the specific ViT-B-32 OpenAI weights as trained with QuickGELU. [OpenAI reference implementation](https://github.com/openai/CLIP/blob/main/clip/model.py) · [OpenCLIP checkpoint registry for 2.32.0](https://github.com/mlfoundations/open_clip/blob/v2.32.0/src/open_clip/pretrained.py)

## Paired development experiment

Both runs loaded the local `open_clip_model.safetensors` checkpoint with SHA-256 `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`. Runtime inspection found 12 GELU image blocks and 12 GELU text blocks in `ViT-B-32`, and 12 QuickGELU blocks per tower in `ViT-B-32-quickgelu`. Embedding dimension, vision and text tower sizes, preprocessing and token IDs agreed. Each run separately encoded the same 40 development images and the two fixed prompts on CPU in inference mode. Experimental embeddings stayed in memory.

Images used RGB, bicubic resize on the shorter side, a 224 × 224 center crop and the OpenAI channel normalization. Both towers returned unit-length float32 vectors of dimension 512. The tokenizer used a 77-token context. Replaying GELU reproduced the original development image vectors within 1.79 × 10⁻⁷ per component and the complete ID order of the original V2 and V4 rankings. The baseline embedding file retained SHA-256 `9032cd2e76fa5203f3b579c7923f40c191fafb6a9ff411a4e6230fb51d1ea393`.

| Method and activation | P@5 | P@10 | P@20 |
| --- | --- | --- | --- |
| Original V2 · GELU | 0.00 | 0.10 | [0.10, 0.20] |
| Original V2 · QuickGELU | 0.00 | 0.00 | [0.10, 0.20] |
| Optimized V2 · GELU | [0.80, 1.00] | [0.50, 0.70] | [0.35, 0.50] |
| Optimized V2 · QuickGELU | [0.60, 1.00] | [0.60, 0.80] | [0.45, 0.60] |
| Original V4 · GELU | [0.60, 0.80] | [0.70, 0.80] | [0.50, 0.55] |
| Original V4 · QuickGELU | [0.40, 0.60] | [0.60, 0.70] | [0.50, 0.55] |

Brackets give the precision bounds permitted by the stored human decisions. Original V2 and V4 use “A person next to a car”. Optimized V2 uses “A street scene with a person beside a car.” The original hybrid weights 0.45 / 0.20 / 0.35, thresholds and tie rules were identical across the two runs.

| Method | Images changing rank / 40 | Top‑5 / 10 / 20 shared IDs | Spearman ρ | Largest rank shift |
| --- | ---: | --- | ---: | ---: |
| Original V2 | 37 | 4 / 8 / 19 | 0.946529 | 11 |
| Optimized V2 | 34 | 4 / 7 / 18 | 0.869418 | 16 |
| Original V4 | 29 | 4 / 9 / 19 | 0.980675 | 6 |

QuickGELU removed the original V2 control's only confirmed positive from its first ten results. For the optimized text query, it brought a sixth confirmed positive into the first ten and reduced the number of confirmed positives in the first five from four to three. Switching activation therefore has a measurable, prompt-dependent effect on this split. V1, V3 and the zero-CLIP hybrid depend only on YOLO features. Complete ordered IDs, scores, encoder diagnostics and uncertainty blockers are available in [final_development_metrics.json](final_development_metrics.json).

## Implications for the draft lock

V1 is independent of CLIP. The draft preserves GELU for the registered CLIP comparisons and identifies QuickGELU as the checkpoint-compatible sensitivity run. If QuickGELU is adopted in a later approval, regenerate the image embeddings and text query vectors under a distinct architecture/checkpoint/preprocessing cache key. Verify the manifest, embedding index, checksums, unit norms and development replay before evaluating candidate. The current 200-row embedding artifact contains GELU features.

Selection and paired inference used only development images and human decisions. After selection, the standard dataset validator checked file integrity across the 200-image manifest. That check supplies no relevance labels or retrieval scores. The frozen review and input digests are recorded in the [draft lock](parameter_lock_draft.json).
