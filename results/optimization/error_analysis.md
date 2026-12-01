# Development error analysis · 30 November 2026

The four Top-10 sheets show the original V1–V4 rankings against the completed blind review. The CSV snapshot used here has SHA-256 `935c5cfe074d97fdb599cb85b7d4aab190e3c588261ef51c80c399e4025895bb`. A later review can change relevance counts and precision without changing any retrieval score.

## What the retrieval errors look like

- **V2 retrieves traffic context.** Its first nine results are BDD100K negatives. Rank 1 (`334a5532-626459bd`, cosine 0.294820) shows a sunlit parking lot through a windshield. YOLO found 13 cars and zero people there. Across the first five V2 images it found both target classes in just one. Rank 10 is the first confirmed Positive. In the opposite direction, `wiki_11297098` is a confirmed Positive at V2 rank 37 and V3 rank 2. The global embedding can give a high score to a driving scene without localizing an adjacent pair. [V2 contact sheet](contact_sheets/top10_v2.png)
- **Class co-occurrence retrieves positives but also admits out-of-scope material.** All ten V1 results are Wikimedia. Eight are confirmed Positive, one is Uncertain and one is Outside Scope. The latter, `wiki_79893214`, is V1 rank 2. Its person and cars score highly for class presence even though the reviewer assigned Outside Scope. Three confirmed positives have no detected person–car pair at the saved threshold, including `wiki_38359413`. This limits how many positives a pair requirement can retrieve. [V1 contact sheet](contact_sheets/top10_v1.png)
- **2D overlap saturates.** The first six V3 records all have spatial score 1.0 and zero box edge gap. They include four confirmed positives, one Uncertain and one Outside Scope. The highest-scoring pair in a crowded scene can overlap in projection even when visual adjacency is ambiguous. For example, V3 evaluated ten pairs for `wiki_71795049`, which the reviewer marked Uncertain. [V3 contact sheet](contact_sheets/top10_v3.png)
- **Hybrid inherits both effects.** The original V4 places `wiki_71795049` first and the Outside Scope image fourth. Its tenth result is the BDD100K Negative `92279158-82689284`. Removing the CLIP term in the selected hybrid raises the number of confirmed positives in the first ten from seven to eight. Four grid settings tie on all three selection bounds, so this run does not identify a unique optimum. [V4 contact sheet](contact_sheets/top10_v4.png)

## Why the domains change the result

The source comes from the split manifest. Each source-specific ranking retains the scores and relative order from the combined development ranking. Each source has 20 images, so K = 5, 10 and 20 are valid throughout. Brackets below bound official precision while human decisions are uncertain.

| Development pool | Positive | Negative | Uncertain | Outside Scope | Images with both YOLO classes |
| --- | ---: | ---: | ---: | ---: | ---: |
| BDD100K, 20 images | 0% | 100% | 0% | 0% | 4 |
| Wikimedia Commons, 20 images | 65% | 10% | 20% | 5% | 12 |
| Combined, 40 images | 32.5% | 55% | 10% | 2.5% | 16 |

| Method | Mean score BDD / Wikimedia | Combined P@10 | BDD P@10 | Wikimedia P@10 |
| --- | --- | --- | --- | --- |
| V1 class | 1.4973 / 2.2490 | [0.80, 0.90] | 0.00 | [0.80, 0.90] |
| V2 semantic | 0.2472 / 0.2233 | 0.10 | 0.00 | [0.60, 0.80] |
| V3 spatial | 0.0717 / 0.5724 | [0.80, 0.90] | 0.00 | [0.80, 0.90] |
| V4 hybrid | 0.3164 / 0.4459 | [0.70, 0.80] | 0.00 | [0.80, 0.90] |

The fifth BDD result in V2 already scores 0.255367, above the highest Wikimedia result (0.250928). Changing to “A street scene with a person beside a car.” reverses the source composition of the first five from five BDD scenes to five Wikimedia scenes, containing four confirmed positives and one Uncertain. V1 and V3 directly reward the target detections and pair geometry, both stronger on Wikimedia in this sample. V4 inherits that pattern. Differences in how scenes are framed, the frequency of detected pairs, and the human relevance rate are confounded with source. The 20 BDD negatives cannot establish how any method ranks relevant BDD scenes. The full score distributions, source fractions and all three K values are in [domain_analysis.json](domain_analysis.json).

## CLIP implementation checks

The offline CPU replay used the same OpenCLIP 2.32.0 ViT-B-32 architecture for both modalities and the cached OpenAI weights (SHA-256 `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`). RGB conversion, bicubic shorter-side resize to 224, 224×224 center crop and the checkpoint's channel normalization reproduced all 40 stored development vectors within 1.8×10⁻⁷ per component. Center cropping can remove peripheral cues in wide dashcam images. Its impact on relevance was not measured separately.

The model tokenizer used a 77-token context. Re-encoding the unpunctuated English control reproduced its model-and-query-keyed text cache within 2.4×10⁻⁷ per component. Image and text norms were within 1.2×10⁻⁷ of one. The audit checked all 200 manifest/index positions, all 40 development image cache keys (ID + image SHA-256), and the descending V2 scores against the dot product on unit vectors. The largest difference from the six-decimal CSV scores was 4.84×10⁻⁷ or less.

One implementation limitation survives these checks. OpenCLIP records QuickGELU for the trained checkpoint, while the baseline architecture uses GELU in both towers. All prompt trials preserve that choice so their comparison isolates prompt wording. The experiment does not estimate the effect of changing activation, which would require consistent new image and text embeddings. [Diagnostic values and experiment hashes](optimization_summary.json)

## Decisions still affecting precision

| Uncertain ID | Baseline metrics affected |
| --- | --- |
| `wiki_71795049` | V1 at 10/20, V2 at 20, V3 and V4 at 5/10/20 |
| `wiki_40887835` | V2 at 20 |
| `wiki_146691467` | V3 at 20 |
| `wiki_24321675` | Outside the combined Top-20 of all 16 tested configurations. It still affects Wikimedia P@20. |

The archived evaluation counted five Uncertain. Its additional ID, `wiki_11297098`, is Positive in the current CSV. All intervals use confirmed positives / K and (confirmed positives + Uncertain) / K. Outside Scope contributes zero while retaining its original rank.
