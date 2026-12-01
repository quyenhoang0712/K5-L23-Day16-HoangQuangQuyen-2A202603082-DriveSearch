# Day16-DriveSearch · Final Technical Report

- **Project:** DriveSearch (`Day16-DriveSearch`) — *Semantic Image Retrieval in Traffic Contexts* (Lab AI20K L2-L3 Day 16 · Topic B)
- **Author:** **Hoàng Quảng Quyền** (`MSHV: 2A202603082` · GitHub: [`quyenhoang0712`](https://github.com/quyenhoang0712))
- **Role:** Phát triển dự án, thiết kế thực nghiệm, kiểm thử hệ thống, đối chiếu nhãn đánh giá và xác nhận kết quả cuối cùng.

---

## 1. Backup & Archive Inspection

- **COCO Backup:** Full snapshot of the prior COCO v1 dataset (`data/development/images`, `data/candidate/images`, `data/hold/images`, `data/metadata`, `features`, `evaluation`, `results`, `configs`) archived in `backups/coco_v1/` (gitignored). Model weights and Search Engine V1–V4 code were preserved.
- **Archive Verification (Staged in `data/staging/`):**
  1. `BDD100K_Day16_100_images.zip`: **100** JPEG images (`1280x720`), accompanied by `LICENSE.md` (`BDD100K License`, UC Berkeley / Regents), `SOURCE_README.md`, `manifest.csv` (`20` `train` -> `development`, `80` `val` -> `candidate`), and `selection_report.json`.
  2. `images.zip`: **128** `wiki_*.jpg` images (`112` JPEG, `16` MPO; `604–8368 x 426–7003`) with no internal text manifest. Rather than assuming BDD100K origin, all 128 files were queried against the official **Wikimedia Commons API** (`https://commons.wikimedia.org/w/api.php`), achieving **128 / 128 (100%) cryptographic SHA-1 matches** and verified Creative Commons / CC0 / Public Domain metadata (`CC BY-SA 4.0: 30`, `CC BY 2.0: 19`, `CC0: 18`, `CC BY-SA 3.0: 17`, `CC BY 4.0: 12`, `Public domain: 12`, `CC BY-SA 2.0: 9`, `CC BY 3.0: 8`, `CC BY 3.0 de: 1`, `CC BY-SA 3.0 it: 1`, `CC BY-SA 2.5: 1`).

---

## 2. Quality Control, Deduplication & Quarantine

| Source | Input | Corrupted | QC Rejected | Dup Rejected | Eligible | Selected (Dev / Cand) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BDD100K** (`BDD100K_Day16_100_images.zip`) | 100 | 0 | 0 | 0 | 100 | **100** (`20` / `80`) |
| **Wikimedia Commons** (`images.zip`) | 128 | 0 | 26 | 0 | 102 | **100** (`20` / `80`, `2` surplus quarantined) |
| **Total** | **228** | **0** | **26** | **0** | **202** | **200 (`40` dev / `160` cand)** |

- **Night / Low-Luminance Policy:** 4 dark BDD100K night-driving images (`mean_luminance` `7.4–23.0`) were visually verified to show clear road markings, traffic signals, and vehicles and were **retained** (`qc_rejected = 0`).
- **26 Wikimedia QC Exclusions (moved to `data/quarantine/images/`, logged in `data/metadata/quarantine_manifest.csv`):** 7 paintings/drawings/postage stamp/mural (`wiki_804779`, `wiki_1350613`, `wiki_1350708`, `wiki_63592977`, `wiki_66366501`, `wiki_69625802`, `wiki_112030661`), 13 historical pre-digital archival/museum photos, 1 cropped duplicate (`wiki_130087127` cropped from `wiki_79893002`), and 5 off-road/portrait/festival shots.
- **Deduplication & Sequence Leakage Prevention:** `0` exact SHA-256 duplicates, `0` pHash near-duplicates (`<= 6`; `min_intra_split_phash_distance = 10`, `min_cross_split_phash_distance = 12`), and **`0` cross-split video/burst group overlap** (`BDD100K` `00e9be89` kept in dev; `a91b7555` [13 frames] & `957e6dd4` kept in cand; Wikimedia burst sequences grouped before splitting).
- **Manifest SHA-256 (`data/metadata/manifest.csv`):** `de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b`.

---

## 3. Feature Extraction Re-Run (Cached Models, No Re-Download)

Executed offline (`HF_HUB_OFFLINE=1`) using existing cached weights on CPU fallback (`batch_size = 4`):
- **OpenAI CLIP `ViT-B-32` (`openai`):** `(200, 512)` `float32`, L2 norm `[1.0, 1.0]`, `0` NaN/Inf, inference time `29.4584s` (`embeddings_sha256: 9032cd2e...`).
- **YOLO11n (`yolo11n.pt`):** **`1,735` bounding boxes** across 200 images (`person: 804`, `car: 788`, `truck: 62`, `bus: 47`, `motorcycle: 17`, `bicycle: 17`), inference time `27.4689s` (`detections_sha256: aaa5835a...`).
- **`validate_features`:** `passed: true`, `errors: []`.

---

## 4. Phase 3 Search Engine on New Development Split (40 Images)

Query: `"A person next to a car"` (`parameters_locked: false`, `evaluation/development_review.csv` reset to `PENDING_USER_REVIEW` for all 40 images):

| Method | Score Range `[min, max]` | Mean | Top-5 Image IDs (`development`) |
| --- | --- | ---: | --- |
| **V1 (Class Baseline)** | `[0.0000, 2.8848]` | `1.8732` | `wiki_174599088, wiki_79893214, wiki_28238573, wiki_103576519, wiki_38344356` |
| **V2 (CLIP Semantic)** | `[0.1951, 0.2948]` | `0.2353` | `334a5532-626459bd, 92279158-82689284, 802ad4e3-9d3121d3, 5b37ba9e-511c073e, 8289fae6-8b576293` |
| **V3 (2D Spatial)** | `[0.0000, 1.0000]` | `0.3220` | `wiki_118748921, wiki_11297098, wiki_37504794, wiki_71795049, wiki_79893214` |
| **V4 (Hybrid)** | `[0.0466, 0.7512]` | `0.3811` | `wiki_71795049, wiki_118748921, wiki_200575567, wiki_79893214, wiki_38344356` |

## 5. Phase 4.1 — Human Evaluation Tool & Provenance Audit
- **Gradio Blind Review Tool ([`src/review_app.py`](src/review_app.py)):**
  - Serves the 40 `development` images only (`data/development/images/`), displaying `image_id`, `review_order`, and live stats while hiding all V1–V4 scores, CLIP similarities, and YOLO detections.
  - Supports `Positive (1)`, `Negative (2)`, `Uncertain (3)`, `Outside Scope (4)`, `Previous (←)`, `Next (→)`, `Undo (Z)`, atomic auto-save to `evaluation/development_review.csv`, and automatic resume from the first `PENDING_USER_REVIEW` image.
- **Development Precision@K Evaluator ([`src/evaluate_development.py`](src/evaluate_development.py)):**
  - Computes `Precision@5`, `Precision@10`, and `Precision@20` on `development` ONLY after all 40 reviews are completed, and blocks any `(method, K)` whose Top-K contains `Uncertain` (`-1`).
- **Provenance & Mirror Audit ([`src/audit_provenance.py`](src/audit_provenance.py), [`results/provenance_audit.json`](results/provenance_audit.json)):**
  - Live mirror probes: `http://dl.yf.io/bdd100k/` returned HTTP `200`, while `https://bdd-data.berkeley.edu/` returned `SSLCertVerificationError`, `https://doc.bdd100k.com/license.html` failed DNS resolution, and `https://www.bdd100k.com/` timed out. Missing BDD100K upstream archive checksum & weather/timeofday label metadata are recorded honestly alongside UC Berkeley non-commercial restrictions.
  - All `100` active Wikimedia Commons images passed per-image license, URL, artist, and SHA-1 verification (`100/100`, `0` issues).

## 6. Phase 3.3 — Cryptographic Provenance Verification (`results/provenance_verification.json`, `data/metadata/provenance.csv`)

- **Overall Active Provenance Status:** **`200 / 200` `VERIFIED_OFFICIAL`** (0 images classified only by filename/license; all 200 verified via cryptographic SHA-256 or SHA-1).
- **BDD100K Subset Forensic Resolution (`100` images):**
  - **Dataset Ninja `bdd100k` (100K sample TAR, `92,303,360` bytes, `sha256: 81044764...`):** `0 / 100` SHA-256 matches (`train=699, val=109, test=199`).
  - **Dataset Ninja `bdd100k-10k` (10K sample TAR, `203,448,320` bytes, `sha256: 77691a5d...`):** **`100 / 100` SHA-256 matches** and **`100 / 100` split matches**; sample split counts (`train=679, val=86, test=189`) match `selection_report.json` identically, explaining why local `SOURCE_README.md` line 3 says `"BDD100K: Images 10K"`.
  - **Official Berkeley (`http://dl.yf.io/bdd100k/bdd100k_images_10k.zip` & `100k.zip`, `github.com/bdd100k/bdd100k`):** HTTP `Range` extraction + CRC32 + SHA-256 matched **`100 / 100` SHA-256 and `100 / 100` split** in official `bdd100k_images_10k.zip` (`14 / 100` also matched `bdd100k_images_100k.zip`). License matches official `doc/source/license.rst` (UC Berkeley / Regents non-commercial research license; commercial use requires BDD/BAIR Commons or OTL).
  - **Server Access Limitation:** `https://bdd-data.berkeley.edu/` had an SSL hostname mismatch and `https://doc.bdd100k.com/license.html` failed DNS; verification was completed via Berkeley's `dl.yf.io/bdd100k/` mirror and `github.com/bdd100k/bdd100k`.
- **Wikimedia Commons Subset (`100` images):** **`100 / 100` `VERIFIED_OFFICIAL`** (API SHA-1 match, full `license_short`, `license_url`, `author_name`, `description_url`; `0` issues).

## 7. Dataset license and review status
1. **BDD100K Commercial Restriction:** UC Berkeley `BDD100K License` permits educational/research/non-profit use freely; commercial use requires BDD/BAIR Commons membership or UC Berkeley OTL licensing.
2. The user completed the blind review of all 40 development images. The earlier Phase 4.1 precision snapshot records 12 Positive and five Uncertain. The current review has 13 Positive, 22 Negative, four Uncertain, one Outside Scope and zero Pending. `wiki_11297098` is now Positive in the human review CSV.

## 8. Development optimization

Before running trials, we specified five English prompts, their equal-weight normalized embedding ensemble, and six hybrid weight settings in `configs/optimization.yaml`. All hybrid trials use the original English query. The selection rule maximizes the lower bound of P@10, then P@5, then P@20. A full tie uses the predeclared trial order. The historical rankings, original V2 query (without a final period) and original V4 weights remain available in the development snapshot.

| Development method | P@5 | P@10 | P@20 |
| --- | --- | --- | --- |
| V1 class | **0.80** | [0.80, 0.90] | [0.50, 0.55] |
| V2 original | 0.00 | 0.10 | [0.10, 0.20] |
| V3 spatial | [0.60, 0.80] | [0.80, 0.90] | [0.50, 0.60] |
| V4 original, 0.45 / 0.20 / 0.35 | [0.60, 0.80] | [0.70, 0.80] | [0.50, 0.55] |
| Best semantic prompt, “A street scene with a person beside a car.” | [0.80, 1.00] | [0.50, 0.70] | [0.35, 0.50] |
| Five-prompt ensemble | [0.40, 0.60] | [0.30, 0.50] | [0.20, 0.30] |
| Selected hybrid, 0.00 / 0.25 / 0.75 | [0.60, 0.80] | [0.80, 0.90] | [0.50, 0.55] |

A single value is official development precision. A bracket gives the lowest and highest precision compatible with the human labels. Outside Scope always occupies a retrieved slot and contributes zero. Four hybrid configurations tied on all three bounds. The first was selected by protocol. V1 ties their P@10 lower bound and wins the P@5 tie-break. The complete trials are in [prompt_comparison.csv](results/optimization/prompt_comparison.csv) and [hybrid_sweep.csv](results/optimization/hybrid_sweep.csv).

All 20 BDD100K development images are Negative. Wikimedia contains the 13 confirmed positives, two negatives, four Uncertain and one Outside Scope. Original V2 has higher mean cosine on BDD (0.2472 versus 0.2233), while the detector finds both target classes in 12 Wikimedia images versus four BDD images. V2 takes all five of its top results from BDD. V1, V3 and V4 each take all five from Wikimedia. Re-encoding all 40 development images reproduced the stored features, and the saved cosine scores agree with unit-vector dot products to six-decimal rounding. The checkpoint specifies QuickGELU training while the baseline model uses GELU. The subsequent paired development audit in section 9 measures the effect of changing activation. [Cross-domain distributions](results/optimization/domain_analysis.json) · [Post-review error analysis](results/optimization/error_analysis.md)

**Proposal for Phase 4.3.** Carry V1 forward as the primary method for the person/car query. For a four-method comparison, the proposed semantic prompt is “A street scene with a person beside a car.” and the proposed hybrid weights are 0.00 CLIP, 0.25 class confidence and 0.75 spatial. Keep seed 82, detector confidence 0.25, NMS IoU 0.45 and the existing 2D spatial thresholds. Recompute using the same protocol after any human revisions, then record the agreed inputs and checksums. The selection uses the tuning split itself. Candidate performance was unmeasured at this stage.

Dataset, feature and development search validators all passed, including all six metadata checksums, the four deterministic ranking orders and the development/candidate isolation checks. The human review CSV retained its original SHA-256 after verification.

## 9. Final development replay and CLIP architecture audit

The current human review contains 13 Positive, 22 Negative, four Uncertain and one Outside Scope. Recomputing the six finalists reproduced their Phase 4.2 bounds at K = 5, 10 and 20. V1, V3 and the zero-CLIP hybrid each retrieve eight confirmed positives in their first ten. Their respective counts in the first five are four, three and three. V1 therefore wins under the registered lower-bound order 10 → 5 → 20. Its official P@5 is 0.80, with P@10 bounded at [0.80, 0.90] and P@20 at [0.50, 0.55]. [Six-method comparison and source counts](results/optimization/final_model_selection.md)

For the paired audit, the two CLIP architectures used identical weights, token IDs and image transforms. Both image and text features were recomputed on development. QuickGELU changed 37/40 positions for original V2, 34/40 for optimized V2 and 29/40 for original V4. P@10 changed from 0.10 to 0.00 for original V2, from [0.50, 0.70] to [0.60, 0.80] for optimized V2, and from [0.70, 0.80] to [0.60, 0.70] for original V4. The primary V1 method uses YOLO11n. The proposed CLIP controls retain the measured GELU pipeline, with the checkpoint-compatible QuickGELU result recorded separately. [Technical evidence](results/optimization/technical_audit.md)

All 20 BDD development decisions are Negative. Wikimedia supplies all 13 confirmed positives. The original semantic ranker places five BDD images in its Top‑5, while all five optimized-prompt results come from Wikimedia. Estimating sensitivity to relevant BDD scenes requires examples of that outcome. The present ranking and prevalence evidence does not isolate a causal source effect.

The approval draft records the 40-image review checksum, the 200-image manifest and split checksums, CLIP and detector weights, feature artifacts and the four archived ranking checksums, establishing the baseline later formalized in section 10. [Draft lock](results/optimization/parameter_lock_draft.json) · [Proposed parameters](configs/search_final.yaml)

---

## 10. Phase 4.4 — Parameter Lock & Confirmed Independent Candidate Evaluation (`HUMAN_VERIFIED`)

Following explicit confirmation of the Phase 4.3 configuration (`primary_method: v1`, `CLIP activation: GELU` with preserved feature cache, and QuickGELU retained as a development ablation), parameters were officially locked without further tuning, candidate rankings were generated on the **160 candidate images** (`80 BDD100K + 80 Wikimedia Commons`), and the **89 unique images** of **Mode B2 — Cross-Domain Pooled Top-20** were inspected and formally confirmed:

- **Locked configuration & lock record**: [configs/search_locked.yaml](configs/search_locked.yaml) (`parameters_locked: true`, `active_split: candidate`, `seed: 82`, `top_k_values: [5, 10, 20]`, YOLO `conf=0.25` / `iou=0.45`) and [results/optimization/parameter_lock.json](results/optimization/parameter_lock.json) (verifying `manifest.csv` SHA-256 `de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b`, Phase 4.3 draft/metrics checksums, and both model checkpoints). Historical proposal [configs/search_final.yaml](configs/search_final.yaml) and baseline [configs/search.yaml](configs/search.yaml) remain intact.
- **Six distinct locked comparison methods** (never conflating original vs optimized prompts/weights):
  1. `v1` — V1 Class Search (`["person", "car"]`, primary locked method)
  2. `v2` — V2 CLIP original prompt (`"A person next to a car"`, ViT-B-32 GELU)
  3. `v3` — V3 Spatial Search
  4. `v4` — V4 Hybrid original weights (`0.45 / 0.20 / 0.35`, original prompt)
  5. `prompt_4` — CLIP optimized prompt (`"A street scene with a person beside a car."`, ViT-B-32 GELU)
  6. `hybrid_1` — Class + Spatial optimized weights (`0.00 / 0.25 / 0.75`)
- **Final Human Verification & Provenance**:
  - **Final Reviewer**: **Hoàng Quảng Quyền** (`MSHV: 2A202603082`) — Status: `HUMAN_VERIFIED`.
  - **Official Ground Truth Source**: `evaluation/private/candidate_review.csv` (`89 REVIEWED` in Mode B2: **32 Positive, 52 Negative, 5 Uncertain, 0 Outside Scope**; `71` non-pooled candidate rows remain `PENDING_USER_REVIEW`).
  - **Audit & History Preservation (`evaluation/private/history/`)**: Initial pre-confirmation snapshots (`candidate_review_initial_pending.csv`, `candidate_ai_review_initial.csv`), Pass 2 cross-check records (**27 / 29 = 93.10%** initial agreement; 2 conservative `Uncertain` assignments: `93fcc01f-00000000`, `ab309345-00000000`), and SHA-256 verification ledger (`human_confirmation_record.json`) are preserved in private history. [evaluation/development_review.csv](evaluation/development_review.csv) remains untouched.
  - **Evaluation Scope & Metrics Policy**: `evaluation_scope = POOLED_TOP_20_CROSS_DOMAIN`; `Recall@K` and `mAP` remain prohibited (`PROHIBITED_WITHOUT_FULL_160_GROUND_TRUTH`) because only the 89 pooled Top-20 images across Combined, BDD100K, and Wikimedia Commons are reviewed rather than all 160 candidates. When `Uncertain` items appear inside Top-K, exact bounds `[lower, upper]` are reported (`lower`: Uncertain counted negative; `upper`: Uncertain counted positive).

### 10.1 Combined Candidate Evaluation (`n = 160` pool; `32 Positive / 52 Negative / 5 Uncertain / 0 Outside Scope / 71 Pending`)

| Method | Precision@5 | Precision@10 | Precision@20 | Top-5 Source Split | Top-10 Source Split | Top-20 Source Split |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **`v1` (Locked Primary)** | **0.8000** (4/5) | 0.7000 (7/10) | 0.6000 (12/20) | 5 Wikimedia | 9 Wikimedia / 1 BDD | 16 Wikimedia / 4 BDD |
| `v2` (CLIP Original) | 0.0000 (0/5) | [0.2000, 0.3000] (2+, 1?) | [0.1500, 0.2500] (3+, 2?) | 5 BDD | 9 BDD / 1 Wikimedia | 19 BDD / 1 Wikimedia |
| `v3` (Spatial Search) | 0.6000 (3/5) | 0.4000 (4/10) | [0.6000, 0.6500] (12+, 1?) | 4 Wikimedia / 1 BDD | 8 Wikimedia / 2 BDD | 15 Wikimedia / 5 BDD |
| `v4` (Hybrid Original) | **0.8000** (4/5) | 0.7000 (7/10) | 0.7000 (14/20) | 5 BDD | 6 BDD / 4 Wikimedia | 12 Wikimedia / 8 BDD |
| `prompt_4` (CLIP Opt) | [0.4000, 0.6000] (2+, 1?) | [0.5000, 0.6000] (5+, 1?) | [0.3500, 0.4000] (7+, 1?) | 4 Wikimedia / 1 BDD | 7 Wikimedia / 3 BDD | 13 Wikimedia / 7 BDD |
| `hybrid_1` (Class+Spatial Opt) | **0.8000** (4/5) | **0.8000** (8/10) | **0.7500** (15/20) | 4 Wikimedia / 1 BDD | 9 Wikimedia / 1 BDD | 15 Wikimedia / 5 BDD |

### 10.2 Cross-Domain Candidate Evaluation (`BDD100K n = 80` vs `Wikimedia Commons n = 80`)

| Method | BDD100K P@5 | BDD100K P@10 | BDD100K P@20 | Wikimedia P@5 | Wikimedia P@10 | Wikimedia P@20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1` (Locked Primary)** | 0.4000 (2/5) | 0.4000 (4/10) | 0.3500 (7/20) | **0.8000** (4/5) | 0.6000 (6/10) | 0.6500 (13/20) |
| `v2` (CLIP Original) | 0.0000 (0/5) | [0.2000, 0.3000] (2+, 1?) | [0.1500, 0.2500] (3+, 2?) | 0.2000 (1/5) | 0.2000 (2/10) | [0.3500, 0.4000] (7+, 1?) |
| `v3` (Spatial Search) | **0.8000** (4/5) | **0.9000** (9/10) | **0.4500** (9/20) | 0.4000 (2/5) | 0.5000 (5/10) | [0.5000, 0.5500] (10+, 1?) |
| `v4` (Hybrid Original) | **0.8000** (4/5) | 0.8000 (8/10) | **0.4500** (9/20) | 0.4000 (2/5) | 0.5000 (5/10) | [0.5500, 0.6000] (11+, 1?) |
| `prompt_4` (CLIP Opt) | [0.6000, 0.8000] (3+, 1?) | [0.3000, 0.5000] (3+, 2?) | [0.1500, 0.3000] (3+, 3?) | 0.4000 (2/5) | 0.4000 (4/10) | 0.3500 (7/20) |
| `hybrid_1` (Class+Spatial Opt) | **0.8000** (4/5) | 0.8000 (8/10) | **0.4500** (9/20) | **0.8000** (4/5) | **0.8000** (8/10) | **0.7000** (14/20) |

- **Observed Cross-Domain Findings**:
  - In **Combined**, the locked primary `v1` achieves `P@5 = 0.8000`, `P@10 = 0.7000`, `P@20 = 0.6000`, while candidate evaluation shows `hybrid_1` (`Class + Spatial` optimized weights `0.00 / 0.25 / 0.75`) reaching `0.8000 / 0.8000 / 0.7500` and original `v4` reaching `0.8000 / 0.7000 / 0.7000` (the paired comparison appears in section 11).
  - Across **BDD100K**, `v3` Spatial Search (`0.80 / 0.90 / 0.45`) and hybrid methods `v4` / `hybrid_1` (`0.80 / 0.80 / 0.45`) outperform `v1` (`0.40 / 0.40 / 0.35`), whereas across **Wikimedia Commons**, `hybrid_1` (`0.80 / 0.80 / 0.70`) and `v1` (`0.80 / 0.60 / 0.65`) achieve the strongest Precision@K. Top-K source-composition differences are reported descriptively without inferring domain bias solely from retrieval proportions.
  - All official metrics and provenance metadata are recorded in [results/candidate/candidate_metrics.json](results/candidate/candidate_metrics.json).

---

## 11. Phase 5 · Ablation study and error analysis

The confirmed candidate CSV and both historical snapshots match the review receipt. Eighty-nine AI-assisted decisions have recorded batch confirmation by the reviewer. The 71 other candidate images are Pending. The source-filtered and Combined lists together cover every image needed to evaluate the six registered methods at K = 5, 10 and 20. [Input digests and evaluation scope](results/ablation/ablation_report.md)

| Combined candidate | P@5 | P@10 | P@20 |
| --- | ---: | ---: | ---: |
| V1 Class Search, locked primary | 4/5 | 7/10 | 12/20 |
| Hybrid 1, best observed candidate method | 4/5 | 8/10 | 15/20 |
| Absolute change | 0 pp | +10 pp | +15 pp |
| Relative change | 0% | +14.29% | +25% |

Original V4 retrieves 14 confirmed positives in the first twenty. Hybrid 1 gains one more, with changes to CLIP, class and spatial weights together. Prompt 4 improves Combined candidate P@10 by 20–40 percentage points over original V2 after accounting for unresolved labels. The archived development activation experiment gives P@10 changes of −10 pp for original V2, +10 pp for Prompt 4 and −10 pp for original V4. [Paired contrasts](results/ablation/ablation_summary.csv)

V1 has eight confirmed Negatives in its candidate Top-20, each with both classes visible in the review. Original V2 ranks a BDD100K road scene with cars and no visible person first. V3 ranks a Wikimedia crossing first despite its confirmed Negative label. Another crossing at rank 18 is Uncertain and accounts for the width of V3’s Combined P@20 interval. The case notes record which features can be verified from the image, saved detections or scoring rule, and which causes remain hypotheses. [Eight reviewed cases](results/ablation/error_analysis.md)

At candidate P@10, V3 reaches 0.90 on BDD100K and 0.50 on Wikimedia, while V1 reaches 0.40 and 0.60. All 20 development BDD images are Negative. Candidate pooling yielded nine confirmed positives among 44 reviewed BDD images and 23 among 45 reviewed Wikimedia images. Because pooling selects images retrieved by these methods, those proportions cannot estimate prevalence among the 160 candidates. [Cross-domain precision with bounds](results/ablation/charts/03_cross_domain.png)

All four validators confirmed deterministic replay of development and locked candidate rankings alongside full split/leakage isolation.

---

## 12. Phase 6 · DriveSearch Web Demo

The interactive **DriveSearch Web Demo** provides a read-only local retrieval and evaluation explorer backed by FastAPI ([`backend/app.py`](backend/app.py), [`backend/store.py`](backend/store.py)) and React 19 + TypeScript + Vite ([`frontend/src/`](frontend/src/)):

- **Integrity & Privacy Isolation:** At startup, `ResearchStore` cryptographically checks `configs/search_locked.yaml`, `parameter_lock.json`, `manifest.csv`, and all six frozen `ranking_*.csv` files via SHA-256; zero private per-image review labels leave the backend API.
- **Core Capabilities:**
  - **Search Explorer (`#search`):** Defaults to locked primary `V1 Class Search`, exposes all 6 locked comparison methods, supports EN/VI queries (`"A person next to a car"` / `"Người ở cạnh ô tô"`), source filtering (`Combined`, `BDD100K`, `Wikimedia Commons`), Top `5 / 10 / 20`, Grid/List switching, and click-to-inspect **YOLO11n Bounding Box Modal** (`1,735` cached detections).
  - **Algorithm Comparison (`#compare`):** Side-by-side ranking comparison with paired `Precision@K` bounds from [precision_change.py](src/precision_change.py).
  - **Research Dashboard (`#research`):** Direct projection of `200` total images (`40` dev, `160` candidate), `89` reviewed, `71` pending, `200/200` provenance verified, `1,735` YOLO detections, `6` methods, all `7` Phase 5 ablation charts, preserving `V1 Class Search` as **Locked Primary Method** and `Hybrid 1` as **Best Observed Candidate Performance · Combined**.
  - **Dataset Explorer (`#dataset`):** Paginated browsing across all 200 frames (`12`/page) by source and split.
  - **Accessibility & UX:** Full English / Vietnamese localization, persistent Dark / Light theme, responsive mobile navigation drawer, and unified launcher [scripts/run_demo.sh](scripts/run_demo.sh) documented in [DEMO_GUIDE.md](DEMO_GUIDE.md).

---

## 13. Final Verification & Integrity Checksums

- **Validators:** `validate_dataset`, `validate_features`, `validate_search`, and `validate_candidate --config configs/search_locked.yaml` all pass with `passed: true` and `errors: []`.
- **Frontend Build:** `npm --prefix frontend run build` (`tsc --noEmit && vite build`) passes cleanly with zero errors.
- **Automated Test Suite:** `pytest -v` passes all unit and integration tests covering dataset QC, provenance checks, feature bounds, search replay, optimization constraints, Phase 4.4 parameter locks, Phase 5 ablation bounds, and Phase 6 Web Demo API contracts.
- **Preserved Key Digests:**
  - `data/metadata/manifest.csv`: `de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b`
  - `configs/search_locked.yaml`: `c45c298293f83ff77b07473746a53c6aa96b14c0a688b24d4a13d4c3c81d70a5`
  - `results/optimization/parameter_lock.json`: `d9eb8290088960a75a19d228cc89665002f5d31379bff7ddc095cb111b58d7e0`
  - `evaluation/private/candidate_review.csv`: `2d2e7c5d0e357d9f135b26f71be986c00257d52e0af9ad70813ab789cb1813ff`

---

## 14. Author & Lab Support Tool Declaration

- **Project Author:** **Hoàng Quảng Quyền** (`MSHV: 2A202603082` · GitHub: [`quyenhoang0712`](https://github.com/quyenhoang0712)).
- **Disclosure of AI & Computing Support Tools:** OpenAI **CLIP ViT-B/32** (`open_clip`) and Ultralytics **YOLO11n** serve as the offline visual feature/detection backbones. AI coding and multimodal review tools assisted with software engineering helpers, test authoring, and initial Mode B2 pre-screening (`candidate_ai_review.csv`). All 40 development labels were evaluated blind directly via Gradio, and all 89 Mode B2 candidate labels were verified and finally confirmed (`HUMAN_VERIFIED`) by **Hoàng Quảng Quyền**, with complete verification history preserved in `evaluation/private/history/`.
