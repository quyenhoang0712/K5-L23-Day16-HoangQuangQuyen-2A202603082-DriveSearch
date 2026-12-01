# Final development selection · 30 November 2026

**Proposed primary method: V1 Class Search (YOLO11n).** The preregistered comparison maximizes the confirmed-positive lower bound at K = 10, then 5, then 20. Among the six finalists, V1, V3 and the optimized hybrid each retrieve eight confirmed positives in their first ten. V1 retrieves four in its first five. V3 and the optimized hybrid each retrieve three. The second criterion decides the selection.

| Development method | P@5 | P@10 | P@20 |
| --- | --- | --- | --- |
| V1 Class Search | **0.80** | [0.80, 0.90] | [0.50, 0.55] |
| Original V2 CLIP | 0.00 | 0.10 | [0.10, 0.20] |
| Optimized V2 prompt | [0.80, 1.00] | [0.50, 0.70] | [0.35, 0.50] |
| V3 Spatial Search | [0.60, 0.80] | [0.80, 0.90] | [0.50, 0.60] |
| Original V4 Hybrid | [0.60, 0.80] | [0.70, 0.80] | [0.50, 0.55] |
| Optimized hybrid | [0.60, 0.80] | [0.80, 0.90] | [0.50, 0.55] |

Official precision is available for fully resolved Top‑K lists. In brackets, the lower endpoint is confirmed positives divided by K, and the upper adds the Uncertain count to the numerator. Outside Scope occupies its retrieved rank and contributes zero. V1's Top‑10 contains eight Positive, one Outside Scope and one Uncertain (`wiki_71795049`). Development served for both tuning and final replay, so these figures describe this split.

## Source composition

| Source | Images | Positive | Negative | Uncertain | Outside Scope |
| --- | ---: | ---: | ---: | ---: | ---: |
| BDD100K | 20 | 0 | 20 | 0 | 0 |
| Wikimedia Commons | 20 | 13 | 2 | 4 | 1 |
| Combined | 40 | 13 | 22 | 4 | 1 |

The original V2 Top‑5 consists of five BDD100K negatives. Its mean cosine is 0.2472 for BDD and 0.2233 for Wikimedia. With the optimized prompt, those means become 0.2357 and 0.2480, and all five highest scores are Wikimedia. YOLO detects both target classes in 4 BDD and 12 Wikimedia images. V1's Wikimedia-only P@10 is [0.80, 0.90], compared with [0.60, 0.80] for original V2. BDD-only precision is zero at every evaluated K for all six methods because every BDD review is Negative. These source groups differ in both scene composition and prevalence. Ranking composition alone cannot identify a causal domain bias.

## Configuration for user confirmation

- **Task and primary ranker.** “A person next to a car”, with class targets person and car. Use YOLO11n detections at confidence 0.25 and NMS IoU 0.45. Retrieval uses the saved tier, score, total detection count, seeded tie index and image ID in that order.
- **Semantic and spatial comparisons.** Use “A street scene with a person beside a car.” for optimized V2. Keep the original English prompt and GELU image/text pipeline for the historical controls. Keep V3's person/car thresholds at 0.25, edge decay at 0.75, vertical overlap threshold at 0.15 and geometry weights at 0.50 / 0.30 / 0.20.
- **Hybrid comparison.** The proposed weights are 0.00 CLIP, 0.25 class confidence and 0.75 spatial. Retain 0.45 / 0.20 / 0.35 as the original control. V1, V3 and the proposed hybrid are independent of the CLIP activation.
- **Split and decision.** Seed 82, K = 5 / 10 / 20, and the existing 40 / 160 split. The manifest digest is `de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b`. Both the config and JSON proposal record `parameters_locked: false`. The user's confirmation remains pending.

The machine-readable draft includes both checkpoint hashes, preprocessing, full tie rules, input digests and the six method definitions. [Search configuration](../../configs/search_final.yaml) · [Parameter lock draft](parameter_lock_draft.json) · [Technical audit](technical_audit.md)
