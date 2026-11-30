# Phase 1 Dataset Preparation Report — Day16-DriveSearch

## 1. Executive Summary

Phase 1 constructed a clean, reproducible, license-verified dataset of **200 traffic-scoped images** from **COCO 2017 validation (`val2017`)** using deterministic sampling (`seed = 82`), partitioned into **40 development images** and **160 candidate images**. All 7 automated validation checks and all 4 `pytest` tests passed after the final execution.

- **Pipeline Scope:** Dataset Preparation only (no CLIP/YOLO models downloaded, no retrieval model built, no UI implemented).
- **Source Optimization:** Instead of downloading the full COCO `val2017` image archive (~5,000 images), `src/download_dataset.py` downloaded `annotations_trainval2017.zip` into `data/cache/`, extracted only `instances_val2017.json` and `captions_val2017.json`, and fetched only the needed individual JPEGs concurrently (`max_workers = 8`) with caching, HTTP Range resume, retries, and `tqdm` progress bars (`35.426 MB` total across the 200 selected images).

## 2. Sampling & Filtering Funnel (COCO 2017 `val2017`)

| Stage | Count | Notes |
| --- | ---: | --- |
| Total COCO `val2017` images | 5,000 | Official `instances_val2017.json` |
| Traffic-scoped pool (`car`, `truck`, `bus`, `motorcycle`, `bicycle`) | 870 | Filtered strictly by vehicle presence; zero `person` or scenario-label filtering |
| Excluded by license policy | 649 | Excluded: 1 `No known copyright restrictions`, 260 `CC BY-NC-SA 2.0`, 223 `CC BY-NC-ND 2.0`, 113 `CC BY-NC 2.0`, 52 `CC BY-ND 2.0` |
| Eligible strict Tier-1 pool (`CC BY 2.0` & `CC BY-SA 2.0`) | 221 | `CC BY 2.0`: 155; `CC BY-SA 2.0`: 66 |
| Selected & verified final dataset (`seed = 82`) | **200** | **Development:** 40 / **Candidate:** 160 / **Shortfall:** 0 |

## 3. Licensing & Attribution Audit

Under `configs/experiment.yaml` (`strict_preferred_only: true`), only `CC BY 2.0` (COCO license ID `4`) and `CC BY-SA 2.0` (COCO license ID `5`) were accepted:

- **CC BY 2.0 (Attribution License):** 143 images (`http://creativecommons.org/licenses/by/2.0/`)
- **CC BY-SA 2.0 (Attribution-ShareAlike License):** 57 images (`http://creativecommons.org/licenses/by-sa/2.0/`)
- **Unknown / Non-Commercial / NoDerivs:** 0 images selected

Flickr oEmbed attribution lookup (`https://www.flickr.com/services/oembed/`) was executed across all 200 selected images (without storing descriptive Flickr titles in public metadata):

- **Verified author & profile URL (`verified_flickr_oembed`):** 161 images
- **Unavailable on Flickr (`oembed_http_404`):** 39 images (recorded transparently in `data/metadata/licenses.csv` alongside preserved `flickr_url` and `flickr_photo_id`)

## 4. Integrity, Deduplication & Anti-Leakage Verification

Executed via `python3 -m src.validate_dataset --config configs/experiment.yaml` (output saved to `results/validation_report.json`):

| Verification Check | Observed Result | Status |
| --- | --- | --- |
| Actual counts vs. target | `total = 200`, `development = 40`, `candidate = 160` | PASS |
| License compliance | 100% CC BY 2.0 / CC BY-SA 2.0; 0 unknown/excluded | PASS |
| Pillow image verification (`verify()` + `load()` + `convert("RGB")`) | 0 corrupted images (`296–640 x 174–640`) | PASS |
| Exact duplicate check (SHA-256) | 0 collisions; 0 cross-split SHA-256 overlap | PASS |
| Near-duplicate check (`pHash`, 64-bit, threshold `<= 6`) | 0 intra-split, 0 cross-split pairs `<= 6` | PASS |
| Minimum observed pHash Hamming distance | Intra-split min = `14`; Cross-split min = `16` | PASS |
| Manifest-to-disk consistency | 0 file/dimension/hash mismatches across 4 CSVs | PASS |
| Ground-truth anti-leakage | 0 prohibited columns in public CSVs; private JSONs isolated in `evaluation/private/` | PASS |
| GitHub raw-data protection | `.gitignore` excludes raw images, cache, and `evaluation/private/` | PASS |
| Reproducibility (`seed = 82`) | Deterministic pool match + byte-identical cached rerun of `split_manifest.csv` | PASS |

## 5. Generated Deliverables

- Configuration: [`configs/experiment.yaml`](configs/experiment.yaml)
- Source Code: [`src/download_dataset.py`](src/download_dataset.py), [`src/validate_dataset.py`](src/validate_dataset.py), [`src/utils.py`](src/utils.py)
- Public Metadata: [`data/metadata/manifest.csv`](data/metadata/manifest.csv), [`data/metadata/sources.csv`](data/metadata/sources.csv), [`data/metadata/licenses.csv`](data/metadata/licenses.csv), [`data/metadata/split_manifest.csv`](data/metadata/split_manifest.csv), [`data/metadata/duplicate_report.csv`](data/metadata/duplicate_report.csv)
- Private Ground Truth (gitignored): `evaluation/private/development_annotations.json`, `evaluation/private/candidate_annotations.json`
- Reports & Tests: [`results/dataset_summary.json`](results/dataset_summary.json), [`results/validation_report.json`](results/validation_report.json), [`tests/test_dataset_pipeline.py`](tests/test_dataset_pipeline.py)

## 6. Unresolved Issues & Limitations

1. **Flickr oEmbed HTTP 404 for 39/200 images:** 39 images returned HTTP 404 from Flickr's oEmbed endpoint (likely deleted, made private, or restricted by the original uploader since COCO 2017 was collected). Their COCO license ID (`4` or `5`), `flickr_url`, and `flickr_photo_id` remain preserved in `licenses.csv` and `sources.csv`, with `author_name` explicitly marked `Unavailable (Flickr oEmbed HTTP 404)`.
2. **Ground-Truth Rare Scenario Annotation Deferred:** Per Phase 1 rules, sampling did not filter by `person next to car` or scenario answer labels. Actual query-level relevance labels (for evaluating rare natural-language queries in later phases) will need to be curated within `evaluation/private/` in a subsequent phase.
3. **216-Image First-Batch Cache Behavior:** With `batch_buffer_size: 16`, the first download batch fetched 216 candidate images to tolerate potential failures/duplicates; the deterministic sequential selector accepted the first 200 valid unique images (`16` extra cached images remain only in `data/cache/images/`, never copied to `data/development/images/` or `data/candidate/images/`).
4. **Retrieval, Modeling & UI Out of Scope:** Retrieval algorithms, embedding extraction (CLIP/YOLO), and user interfaces have not been built yet (reserved for later phases).
