# Phase 5 · Ablation study

**V1 Class Search is the locked primary method.** On Combined candidate it retrieves 4, 7 and 12 confirmed positives in the first 5, 10 and 20 positions. Hybrid 1 retrieves 4, 8 and 15. Hybrid 1 therefore leads the six frozen rankings on candidate under the registered lower-bound order P@10 → P@5 → P@20. V1 won the earlier development selection on the P@5 tie-break. [Selection record](../optimization/final_model_selection.md) · [Parameter lock](../optimization/parameter_lock.json)

## Input integrity and scope

The split contains 40 development images and 160 candidate images, with equal numbers from BDD100K and Wikimedia Commons within each split. The study verifies the lock, seed 82, manifest, model and feature digests, development metrics, private review history and the checksums of all six candidate ranking CSVs. It reproduces 108 published precision cells from ordered image IDs and review decisions, plus nine cells from the archived QuickGELU development experiment. Snapshot digests for the inputs used here follow. [Ranking receipt](../candidate/ranking_summary.json) · [Official candidate metrics](../candidate/candidate_metrics.json)

| Input | SHA-256 |
| --- | --- |
| Manifest | `de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b` |
| Locked YAML | `c45c298293f83ff77b07473746a53c6aa96b14c0a688b24d4a13d4c3c81d70a5` |
| Parameter lock | `d9eb8290088960a75a19d228cc89665002f5d31379bff7ddc095cb111b58d7e0` |
| Final development metrics | `3b29278c8cb6b96df9de2f8a4a2f9983cd706af850ab365529dd14c079687443` |
| Candidate ranking summary | `9b23d0bb9043fc820f0da0b1cc0c51164778cf85350cec31b8a98f603b4d51f8` |
| Candidate metrics | `1a5c6a6b938812c525bc8a4940279ab2b74955639195bcff732c4ded8b819dd9` |
| Private candidate review | `2d2e7c5d0e357d9f135b26f71be986c00257d52e0af9ad70813ab789cb1813ff` |

The private history records AI-assisted review of the pooled images followed by batch confirmation by the named reviewer. The receipt binds the initial pending file, the AI-assisted snapshot and the final review by SHA-256. Its 89 confirmed IDs match the union of the six methods’ Combined and within-source Top-20s. Combined alone covers 64 unique IDs. The 71 other candidate rows retain Pending status. The development split has a separate completed human review.

Every Top-K keeps denominator K. Outside Scope contributes zero. With U Uncertain images and P confirmed positives, the official precision field is empty and the compatible range is [P/K, (P+U)/K]. An unresolved label shared by two rankings takes the same value in both. Absolute change is 100 × (new − old) percentage points. Relative change is 100 × (new − old) / old and is omitted if the baseline can be zero. Intervals express label uncertainty. These descriptive comparisons do not establish statistical significance. [135 comparisons, including both relative and absolute bounds](ablation_summary.csv)

## Combined candidate precision

| Locked method | P@5 | P@10 | P@20 |
| --- | ---: | ---: | ---: |
| V1 Class Search · primary | 0.80 | 0.70 | 0.60 |
| V2 CLIP Original | 0.00 | [0.20, 0.30] | [0.15, 0.25] |
| V3 Spatial Search | 0.60 | 0.40 | [0.60, 0.65] |
| V4 Original Hybrid | 0.80 | 0.70 | 0.70 |
| Prompt 4 · Optimized CLIP | [0.40, 0.60] | [0.50, 0.60] | [0.35, 0.40] |
| Hybrid 1 · Class + Spatial | 0.80 | **0.80** | **0.75** |

## A–D · Comparing the locked methods

Each cell gives the absolute change in percentage points, followed by the relative change in parentheses. The arrow indicates which method is the baseline.

| Contrast | P@5 | P@10 | P@20 |
| --- | ---: | ---: | ---: |
| A · V1 → Hybrid 1 | 0 (0%) | +10 (+14.29%) | +15 (+25%) |
| B · V2 → Prompt 4 | [+40, +60] (undefined) | [+20, +40] ([+66.67%, +200%]) | [+10, +25] ([+40%, +166.67%]) |
| C · V4 → Hybrid 1 | 0 (0%) | +10 (+14.29%) | +5 (+7.14%) |
| D · V1 → V3 | −20 (−25%) | −30 (−42.86%) | [0, +5] ([0%, +8.33%]) |

**A.** Both methods find four positives in the first five, although only three image IDs overlap. At K=20, Hybrid 1 gains three confirmed positives. Its 0.75 spatial term rewards box proximity and overlap. Its 0.25 class term also uses a geometric mean of confidences for a pair, while V1 sorts by class-presence tier and the weaker class confidence. The observed gain measures the practical effect of this combined configuration. [Baseline comparison](charts/02_class_and_spatial.png)

**B.** With GELU, the same image vectors and cosine scoring, changing “A person next to a car” to “A street scene with a person beside a car.” raises the Combined bounds at every K. Relative P@5 improvement is undefined because original V2 has zero confirmed or uncertain hits in its first five. On Wikimedia alone at K=20, Prompt 4 reaches 0.35 against [0.35, 0.40] for original V2. The Combined gain need not hold at every cutoff within a source. [Prompt comparison](charts/05_prompt_engineering.png)

**C.** The weights in CLIP / class / spatial order change from 0.45 / 0.20 / 0.35 in V4 to 0.00 / 0.25 / 0.75 in Hybrid 1. All three coefficients change together. This comparison cannot identify the contribution of removing CLIP alone.

**D.** V3 places three fewer confirmed positives than V1 in the first ten, giving 4/10 versus 7/10. At K=20 both recover twelve confirmed positives, and V3 has one unresolved entry. The within-source comparison below shows how the ordering changes by source. [Six-method figure](charts/01_candidate_precision.png)

## E · Development and candidate

The table gives Combined candidate minus development precision in percentage points. It compares the same method at the same K on two disjoint splits. Development contributed to method selection. Candidate is the subsequent evaluation.

| Method | Δ P@5 | Δ P@10 | Δ P@20 |
| --- | ---: | ---: | ---: |
| V1 Class | 0 | [−20, −10] | [+5, +10] |
| V2 CLIP | 0 | [+10, +20] | [−5, +15] |
| V3 Spatial | [−20, 0] | [−50, −40] | [0, +15] |
| V4 Hybrid | [0, +20] | [−10, 0] | [+15, +20] |
| Prompt 4 | [−60, −20] | [−20, +10] | [−15, +5] |
| Hybrid 1 | [0, +20] | [−10, 0] | [+20, +25] |

V1 reproduces its development P@5 of 0.80. V3 falls from [0.80, 0.90] to 0.40 at P@10. Hybrid 1 retrieves 15 positives at candidate K=20, compared with a development range of 10–11. Split size, source composition near the top, and the available relevant scenes differ. These measurements describe transfer to this particular candidate collection. [Development and candidate figure](charts/04_development_candidate.png)

## Cross-domain results

| Split and source | Images | Positive | Negative | Uncertain | Outside Scope | Pending |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development · BDD100K | 20 | 0 | 20 | 0 | 0 | 0 |
| Development · Wikimedia | 20 | 13 | 2 | 4 | 1 | 0 |
| Candidate · BDD100K | 80 | 9 | 31 | 4 | 0 | 36 |
| Candidate · Wikimedia | 80 | 23 | 21 | 1 | 0 | 35 |

| Candidate method | BDD100K P@5 / P@10 / P@20 | Wikimedia P@5 / P@10 / P@20 |
| --- | --- | --- |
| V1 Class | 0.40 / 0.40 / 0.35 | 0.80 / 0.60 / 0.65 |
| V3 Spatial | 0.80 / 0.90 / 0.45 | 0.40 / 0.50 / [0.50, 0.55] |
| Hybrid 1 | 0.80 / 0.80 / 0.45 | 0.80 / 0.80 / 0.70 |

The within-source figures preserve the order of each frozen ranking after filtering. At K=10, V3 finds nine confirmed positives in BDD100K and five in Wikimedia. V1 finds four and six respectively. The Combined Top-10 is a separate list drawn from both sources, so averaging within-source precision would answer a different question. [All six methods across the three scopes](charts/03_cross_domain.png)

All development positives came from Wikimedia. Candidate review found positives in both sources. The observed 9/44 and 23/45 proportions describe only the reviewed portion of each source. Membership depends on retrieval by at least one method. The 89 pooled judgments support these methods’ Top-K precision, while prevalence over all 160, recall, and mAP require additional ground truth. The selected BDD examples include windshield views with a distant intersection or traffic ahead. The Wikimedia examples include roadside views across a barrier and a close view of a rider next to a car. These observations illustrate differences in framing. The study does not isolate camera viewpoint or source as a cause of the performance difference. [Reviewed image evidence](error_analysis.md)

## F · GELU and QuickGELU on development

The Phase 4.3 paired audit encoded the same 40 images and fixed text with the same OpenAI checkpoint, preprocessing and tokenizer. Both towers used the activation under test. Phase 5 reads the archived rankings and checks the reported precision from the development decisions.

| Method | GELU P@10 | QuickGELU P@10 | Paired change | Shared Top-10 | Positions changed / 40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 CLIP | 0.10 | 0.00 | −10 pp | 8/10 | 37/40 |
| Prompt 4 | [0.50, 0.70] | [0.60, 0.80] | +10 pp | 7/10 | 34/40 |
| V4 Hybrid | [0.70, 0.80] | [0.60, 0.70] | −10 pp | 9/10 | 29/40 |

QuickGELU matches the checkpoint’s training architecture. Its observed effect at K=10 depends on the prompt and method. The locked candidate CLIP controls use the GELU cache. Candidate performance with QuickGELU is unmeasured. [All three cutoffs](charts/06_activation.png) · [Technical audit](../optimization/technical_audit.md)
