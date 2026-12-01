# DriveSearch Web Demo Guide

**Phase 6** provides a local, read-only web workstation built with **React 19 + TypeScript + Vite** (`frontend/`) and **FastAPI** (`backend/`) serving verified frozen rankings, bounding boxes, metadata, ablation charts, and official evaluation metrics from Phases 1–5 without modifying any dataset, parameter lock, or review labels.

---

## 1. Quick Start

Run the unified launcher script from the `Day16-DriveSearch` project root:

```bash
bash scripts/run_demo.sh
```

Or force a fresh production build of the frontend before launching:

```bash
bash scripts/run_demo.sh --build
```

- **Frontend URL (Vite dev + `/api` proxy):** `http://127.0.0.1:5173`
- **Backend URL (FastAPI + built SPA bundle):** `http://127.0.0.1:8000`

Press `Ctrl+C` in the terminal to stop both services cleanly.

---

## 2. Core Features & Navigation

The top bar always provides:
- **Local Engine Indicator** (`Local engine` / `Máy cục bộ`)
- **Language Switcher (`EN` / `VI`)** — dynamically translates UI controls, chart titles, method metadata labels, and synchronizes the evaluated query (`"A person next to a car"` ↔ `"Người ở cạnh ô tô"`)
- **Theme Switcher (`Dark` / `Light`)** — adapts CSS color tokens and browser `<meta name="color-scheme">`
- **Responsive Mobile Drawer** — collapsible navigation drawer below `960px` viewport width

### Page 1 · Search Explorer (`#search`)
- **Default Locked Method:** `V1 Class Search` (`v1`), with instant switching across all **6 locked methods** (`v1`, `v2`, `v3`, `v4`, `prompt_4`, `hybrid_1`)
- **Source Filters:** `All sources` (`Combined`, 160 candidate frames), `BDD100K` (80 frames), `Wikimedia Commons` (80 frames)
- **Top-K Cutoffs:** `Top 5`, `Top 10`, `Top 20`
- **Layout Modes:** Grid view and horizontal List view
- **Strict Protocol Enforcement:** Only the evaluated study query (`"A person next to a car"` / `"Người ở cạnh ô tô"`) executes retrieval; unsupported custom queries display a one-click reset notice rather than inventing ad-hoc runtime scores
- **Keyboard Shortcut:** Press `/` outside inputs to focus the query field

### Image Detail Inspector (Modal)
Click any result card or the hero preview frame (`BDD100K ↗`) to open the **Frame Inspector**:
- High-resolution frame preview (`/api/media/{id}?size=detail`)
- Toggleable **YOLO11n Bounding Boxes** (`Bounding boxes` / `Khung nhận diện`) distinguishing `person` (cyan) and vehicles (`car`, `truck`, `bus`, `motorcycle`, `bicycle` in amber) with per-box confidence
- Full allowlisted provenance metadata: dimensions, split (`development` / `candidate`), provenance verification status (`VERIFIED_OFFICIAL`), method score, rank / combined rank, spatial score (for spatial/hybrid methods), author, license link, and official source link
- Full per-class YOLO detection confidence table

### Page 2 · Algorithm Comparison (`#compare`)
- Side-by-side comparison of any two locked methods on `Combined`, `BDD100K`, or `Wikimedia Commons` across `Top 5`, `Top 10`, `Top 20`
- Displays paired `Precision@K` delta (`pp` and relative `%`) with consistent interval bounds (`[min, max]`) computed from [precision_change.py](src/precision_change.py) when `Uncertain` labels appear

### Page 3 · Research Dashboard (`#research`)
Direct read-only projection of [dataset_summary.json](results/dataset_summary.json), [feature_summary.json](results/feature_summary.json), [provenance_verification.json](results/provenance_verification.json), and [candidate_metrics.json](results/candidate/candidate_metrics.json):
- **Dataset & Evaluation Metrics:**
  - Total images: **200** (`40` Development, `160` Candidate)
  - Reviewed candidate pool: **89** (`71` Pending outside pooled Top-20)
  - Provenance verified: **200/200**
  - YOLO detections: **1,735**
  - Retrieval methods: **6**
  - Ablation charts: **7** (zoomable in modal viewer)
- **Official Designations:** Clearly distinguishes **`V1 Class Search`** as **Locked Primary Method** and **`Hybrid 1 Class + Spatial`** as **Best Observed Candidate Performance · Combined** (`P@5 = 0.80`, `P@10 = 0.80`, `P@20 = 0.75`)

### Page 4 · Dataset Explorer (`#dataset`)
- Paginated browsing across all **200** active frames (`12` frames per page)
- Filter by source (`All sources`, `BDD100K`, `Wikimedia Commons`) and split (`All splits`, `Development`, `Candidate`)
- Click any frame to inspect YOLO boxes, dimensions, license, and source attribution

---

## 3. Verification Commands

Run backend API tests, frontend TypeScript/Vite build, dataset/search/candidate validators, and the full test suite:

```bash
npm --prefix frontend run build
HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False .venv/bin/pytest -v
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_dataset
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_features
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_search
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_candidate --config configs/search_locked.yaml
```

---

## 4. Author & Acknowledgements

- **Project:** DriveSearch (`Day16-DriveSearch`)
- **Author:** Hoàng Quảng Quyền (`MSHV: 2A202603082` · GitHub: [`quyenhoang0712`](https://github.com/quyenhoang0712))
- **Role:** Project development, experimental verification, qualitative review confirmation (`HUMAN_VERIFIED`), and end-to-end demo integration.
- **Vision Models & Tools:** Offline `YOLO11n` detections (`1,735` boxes) and `CLIP ViT-B/32` (`open_clip`) features; AI coding/multimodal support tools were used during engineering and pre-screening workflows with final verification and confirmation by the author.
