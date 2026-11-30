# Day16-DriveSearch (Phase 1 — Dataset Preparation)

**Lab AI20K L2-L3 Day 16 — Topic B:** *Tìm tình huống hiếm từ mô tả bằng ngôn ngữ tự nhiên* (Semantic Image Retrieval in Traffic Contexts).

> **Scope Notice:** This repository currently implements **Phase 1 (Dataset Preparation)** only. No CLIP/YOLO models, retrieval pipelines, training scripts, or UI components are included in this phase.

## Environment

- **Hardware / OS:** macOS ARM64 (Apple M1, 8GB RAM), CPU-only
- **Python:** 3.12
- **Source Dataset:** COCO 2017 Validation (`val2017`), newly sampled with `seed = 82` (no Hackathon dataset reused)

## Project Structure

```text
Day16-DriveSearch/
├── configs/
│   └── experiment.yaml          # Reproducible Phase 1 pipeline configuration (seed=82)
├── data/
│   ├── candidate/images/        # 160 candidate images (gitignored)
│   ├── development/images/      # 40 development images (gitignored)
│   └── metadata/
│       ├── manifest.csv         # Public image manifest (no ground-truth labels)
│       ├── sources.csv          # Provenance (COCO URLs, Flickr URLs, capture timestamps)
│       ├── licenses.csv         # License IDs, usage terms, Flickr author attribution
│       ├── split_manifest.csv   # Deterministic split assignment & selection rank
│       └── duplicate_report.csv # Exact SHA-256 & pHash audit report
├── evaluation/
│   └── private/                 # Isolated COCO annotations & captions (gitignored)
├── results/
│   ├── dataset_summary.json     # Aggregate dataset statistics
│   └── validation_report.json   # Automated validation gate output
├── src/
│   ├── __init__.py
│   ├── utils.py                 # Shared hashing, Pillow verification, license mapping
│   ├── download_dataset.py      # Optimized selective download, dedup, split & attribution
│   └── validate_dataset.py      # 7-gate integrity, license, leakage & reproducibility check
├── tests/
│   └── test_dataset_pipeline.py # Synthetic unit tests + real dataset validation test
├── .gitignore
├── pytest.ini
├── README.md
├── REPORT.md
└── requirements.txt
```

## Setup & Usage

1. Activate the virtual environment and install dependencies:
   ```bash
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Run Phase 1 dataset download & preparation (downloads only COCO 2017 annotations + required individual images with caching, HTTP Range resume, retries, and `tqdm` progress bars):
   ```bash
   python3 -m src.download_dataset --config configs/experiment.yaml
   ```

3. Run dataset validation:
   ```bash
   python3 -m src.validate_dataset --config configs/experiment.yaml
   ```

4. Run unit and integration tests:
   ```bash
   pytest -v
   ```

## Anti-Leakage & Data Governance Rules

- **No Scenario / Target Leakage:** Sampling filters only by traffic vehicle presence (`car`, `truck`, `bus`, `motorcycle`, `bicycle`). It never inspects `person`, `person next to car` spatial relations, captions, or target rare-situation labels.
- **Public vs. Private Isolation:** Public CSVs in `data/metadata/` contain zero object categories, bounding boxes, segmentations, or captions. Original COCO annotations for the 200 selected images are stored exclusively in `evaluation/private/` (`development_annotations.json` and `candidate_annotations.json`).
- **Git Protection:** `.gitignore` excludes `data/development/images/`, `data/candidate/images/`, `data/cache/`, and `evaluation/private/` so raw images and private annotations are never pushed to GitHub.
