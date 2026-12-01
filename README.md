# DriveSearch (`Day16-DriveSearch`)

**Lab AI20K L2-L3 Day 16 — Topic B:** *Tìm tình huống hiếm từ mô tả bằng ngôn ngữ tự nhiên* (Semantic Image Retrieval in Traffic Contexts).

- **Group:** `03082` · **Members (3):** Hoàng Quảng Quyền (`2A202603082`), Hồ Đăng Mạnh (`2A202603092`), Phạm Gia Bách (`2A202603085`) · **GitHub:** [`quyenhoang0712`](https://github.com/quyenhoang0712)
- **Official Topic B Submission Report:** **[B/README.md — Báo cáo nộp bài Đề B (Nhóm 03082)](B/README.md)** · [B/submission.json](B/submission.json) · [B/data_manifest.csv](B/data_manifest.csv) · [B/evidence/selected.csv](B/evidence/selected.csv)

The query is **“A person next to a car”** (“Người ở cạnh ô tô”). V1 Class Search won the preregistered selection on 40 development images and is the locked primary. On 160 candidates, V1 achieved **0.80 / 0.70 / 0.60** at P@5 / P@10 / P@20. Hybrid 1 achieved **0.80 / 0.80 / 0.75**, the highest observed Combined result under the same ordering rule. The candidate evaluation covers the 89 images retrieved into the cross-domain review pool (`HUMAN_VERIFIED` final confirmation by **Hoàng Quảng Quyền**, with 71 unpooled candidates preserved as `Pending`). [Engineering Report](REPORT.md) · [Phase 5 Ablation Report](results/ablation/ablation_report.md) · [Web Demo Guide](DEMO_GUIDE.md)

## Environment & Dataset

- **Hardware / OS:** macOS ARM64 (Apple M1, 8GB RAM), Python 3.12.16, Apple MPS with automatic CPU fallback (no CUDA)
- **Active Dataset (`seed = 82`, 200 images, `537.924 MB`, `200/200 VERIFIED_OFFICIAL`):**
  - **100** images from `BDD100K_Day16_100_images.zip` (`20` development from `train`, `80` candidate from `val`; `BDD100K License`). Cryptographically verified (`100/100` SHA-256 & split match) against **Dataset Ninja BDD100K-10K** (`datasetninja.com/bdd100k-10k`) AND official Berkeley **`dl.yf.io/bdd100k/bdd100k_images_10k.zip`** (`14/100` also overlap `bdd100k_images_100k.zip`).
  - **100** images from `images.zip`, cryptographically verified (`100/100` SHA-1 & license match) via official Wikimedia Commons API (`20` development, `80` candidate; `CC BY*`, `CC BY-SA*`, `CC0`, `Public domain`).
  - Provenance records saved in `data/metadata/provenance.csv` and `results/provenance_verification.json` (`src/verify_provenance.py`).
  - **28** images quarantined in `data/quarantine/images/` (`data/metadata/quarantine_manifest.csv`): 26 artworks/stamps/historical archives/cropped duplicate/non-road portraits + 2 surplus above 200 target

## Project Structure

```text
Day16-DriveSearch/
├── B/                             # Official Day16 Topic B submission folder (schema day16-codex-v1, Group 03082)
│   ├── README.md                  # Full Topic B group report (Nhóm 03082 · 3 thành viên)
│   ├── submission.json            # Experiment protocol (baseline V1 & proposed Hybrid 1 seed=null; split seed=82, K=20)
│   ├── data_manifest.csv          # 200 verified image records (40 dev / 160 pool, SHA-256 & rights)
│   └── evidence/selected.csv      # 40 verified Top-20 evidence rows (baseline=12/20, proposed=15/20)
├── configs/
│   ├── experiment.yaml            # Generalized Phase 3.2 dataset & feature config
│   ├── search.yaml                # Historical V1–V4 baseline
│   └── search_locked.yaml         # Approved six-method configuration for candidate
├── data/
│   ├── development/images/        # 40 traffic dev images (20 BDD100K + 20 Wikimedia) [gitignored]
│   ├── candidate/images/          # 160 traffic cand images (80 BDD100K + 80 Wikimedia) [gitignored]
│   ├── quarantine/images/         # 28 excluded/surplus images [gitignored]
│   └── metadata/
│       ├── manifest.csv           # 200 active images (SHA-256: de499892...)
│       ├── manifest.sha256        # Immutable metadata checksums
│       ├── sources.csv            # Source provenance + video_or_series_group isolation
│       ├── licenses.csv           # Per-source licenses & verified attribution
│       ├── split_manifest.csv     # Seed 82 split assignments
│       ├── duplicate_report.csv   # Exact SHA-256 & pHash audit
│       └── quarantine_manifest.csv
├── evaluation/
│   ├── development_review.csv     # Local human review, 40/40 completed (gitignored)
│   └── relevance_guideline.md     # Visual criteria independent of algorithm scores
├── features/
│   ├── image_embeddings.npy       # (200, 512) float32 L2-normalized CLIP ViT-B/32 embeddings
│   ├── image_index.csv            # Row alignment to manifest.csv
│   └── detections.json            # YOLO11n predictions (1,735 detections across 6 target classes)
├── results/
│   ├── qc_phase32/                # QC report & pre-activation dev contact sheets
│   ├── development/               # Original V1–V4 rankings and Phase 4.1 precision snapshot
│   ├── optimization/              # Trial CSVs, source analysis, current precision and local Top-10 sheets
│   ├── candidate/                 # Six frozen rankings, ranking receipt and official metrics
│   ├── ablation/                  # A–F contrasts, error cases, charts and local contact sheets
│   ├── dataset_summary.json
│   ├── validation_report.json
│   ├── feature_summary.json
│   ├── model_info.json
│   ├── feature_validation.json
├── backend/                       # Read-only FastAPI REST server & SPA delivery
├── frontend/                      # React 19 + TypeScript + Vite Web Demo source
├── scripts/run_demo.sh            # Unified local launcher for Backend + Frontend
├── DEMO_GUIDE.md                  # Phase 6 Web Demo user & verification guide
├── REPORT.md                      # Complete technical report (Phases 1–7)
├── src/
│   ├── prepare_phase32_dataset.py # QC, quarantine, grouping, split & manifest replacement
│   ├── validate_dataset.py        # Source-agnostic dataset validator
│   ├── extract_clip.py / extract_yolo.py / build_index.py / validate_features.py
│   ├── class_search.py / semantic_search.py / spatial_search.py / hybrid_search.py / search_engine.py / validate_search.py
│   ├── review_app.py / optimize_search.py / final_development.py / candidate_evaluation.py / ablation_study.py
└── tests/                         # Unit & integration test suite (dataset, search, evaluation, ablation, web demo)
```

## Review and reproduce Phase 4.2

Use the project Python 3.12 virtual environment and the existing local data and model caches. The dated review has **13 Positive, 22 Negative, 4 Uncertain, 1 Outside Scope, 0 Pending**. The review tool supports exact image ID lookup and an **Uncertain only** filter. Search, filtering and navigation are read-only. A judgment button or its number shortcut saves a decision. Use Undo to restore the previous decision.

```bash
source .venv/bin/activate
export HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False
python -m src.review_app --config configs/search.yaml --host 127.0.0.1 --port 7861
```

After reviewing, run these commands from the project root. The evaluator reports official precision for fully resolved Top-Ks and bounds for the rest. Outside Scope occupies one rank and contributes zero. The optimizer reads the saved baseline, runs the finite protocol on development, and exports Top-10 contact sheets for post-review inspection.

```bash
python -m src.evaluate_development
python -m src.optimize_search --protocol configs/optimization.yaml
python -m src.validate_dataset
python -m src.validate_features
python -m src.validate_search
python -m pytest -q
```

The five prompts, ensemble, six hybrid grid points and tie rules are specified in [the experiment protocol](configs/optimization.yaml). The original V2 prompt and V4 weights are separate controls. Current metrics and checksums are in [the optimization summary](results/optimization/optimization_summary.json). Source-specific precision and visual examples are in [the error analysis](results/optimization/error_analysis.md).

## Phase 4.3 · Development evaluation and historical lock draft

The six-method replay selects **V1 Class Search**. V1, V3 and the optimized hybrid each have a P@10 lower bound of 0.80. V1 wins the P@5 tie-break with four confirmed positives in five results. BDD100K has 0/20 confirmed positives and Wikimedia has 13/20. Candidate evaluation followed in Phase 4.4. [Final selection and all six methods](results/optimization/final_model_selection.md)

The paired architecture audit encoded the same 40 images and two prompts with GELU and QuickGELU. For the optimized V2 query, seven of the first ten IDs were shared and the P@10 bounds moved from [0.50, 0.70] to [0.60, 0.80]. Original V2 P@10 moved from 0.10 to 0.00. The draft retains GELU to reproduce the registered comparisons. QuickGELU matches the checkpoint's training architecture. [Technical audit](results/optimization/technical_audit.md)

Reproduce the Phase 4.3 JSON outputs from the current human review and local model weights:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m src.final_development --config configs/search_final.yaml
```

The draft records seed 82, both checkpoint hashes, prompts, preprocessing, thresholds, hybrid weights, tie rules and evaluation policy. This historical draft preceded the approved Phase 4.4 parameter lock. A change to the approved CLIP architecture requires matching image and text caches before candidate evaluation. [Search configuration](configs/search_final.yaml) · [Draft and checksums](results/optimization/parameter_lock_draft.json) · [Final metrics and rankings](results/optimization/final_development_metrics.json)

---

### Phase 4.4 — Parameter Lock & Confirmed Independent Candidate Evaluation (`HUMAN_VERIFIED`)

Phase 4.4 officially locked the confirmed `v1` + `GELU` configuration (`parameters_locked: true`, primary method `v1`), ran all 6 distinct search methods independently on the **160 candidate images** (`80 BDD100K + 80 Wikimedia Commons`, seed `82`), completed **Mode B2 — Cross-Domain Pooled Top-20** evaluation (**89 unique images**), and recorded the reviewer’s batch confirmation of the AI-assisted decisions:

- **Final Reviewer Attribution**: **Hoàng Quảng Quyền** (`MSHV: 2A202603082`) — Status: `HUMAN_VERIFIED`
- **Official Ground Truth & Provenance History**:
  - Official candidate labels: `evaluation/private/candidate_review.csv` (`89 REVIEWED` across Mode B2: **32 Positive, 52 Negative, 5 Uncertain, 0 Outside Scope**; `71` non-Top-20 candidate rows remain `PENDING_USER_REVIEW`)
  - Preserved initial label snapshots & verification chain: `evaluation/private/history/` (`candidate_review_initial_pending.csv`, `candidate_ai_review_initial.csv`, `human_confirmation_record.json`)
  - Locked config & lock receipt: [configs/search_locked.yaml](configs/search_locked.yaml) · [results/optimization/parameter_lock.json](results/optimization/parameter_lock.json)
  - Candidate rankings & metrics: `results/candidate/ranking_{v1,v2,v3,v4,prompt_4,hybrid_1}.csv` · [candidate_metrics.json](results/candidate/candidate_metrics.json)

#### Official Candidate Evaluation (`POOLED_TOP_20_CROSS_DOMAIN` — 89 Verified Images)

> [!NOTE]
> `Recall@K` and `mAP` remain explicitly disabled (`PROHIBITED_WITHOUT_FULL_160_GROUND_TRUTH`) because only the 89 pooled Top-20 images across Combined, BDD100K, and Wikimedia Commons are reviewed rather than all 160 candidates. Cells formatted as `[lower, upper]` reflect `Uncertain` items inside Top-K.

| Method | Combined P@5 | Combined P@10 | Combined P@20 | BDD100K P@5 | BDD100K P@10 | BDD100K P@20 | Wikimedia P@5 | Wikimedia P@10 | Wikimedia P@20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1` (Locked Primary)** | **0.8000** | 0.7000 | 0.6000 | 0.4000 | 0.4000 | 0.3500 | **0.8000** | 0.6000 | 0.6500 |
| `v2` (CLIP Original) | 0.0000 | [0.2000, 0.3000] | [0.1500, 0.2500] | 0.0000 | [0.2000, 0.3000] | [0.1500, 0.2500] | 0.2000 | 0.2000 | [0.3500, 0.4000] |
| `v3` (Spatial Search) | 0.6000 | 0.4000 | [0.6000, 0.6500] | **0.8000** | **0.9000** | **0.4500** | 0.4000 | 0.5000 | [0.5000, 0.5500] |
| `v4` (Hybrid Original) | **0.8000** | 0.7000 | 0.7000 | **0.8000** | 0.8000 | **0.4500** | 0.4000 | 0.5000 | [0.5500, 0.6000] |
| `prompt_4` (CLIP Opt) | [0.4000, 0.6000] | [0.5000, 0.6000] | [0.3500, 0.4000] | [0.6000, 0.8000] | [0.3000, 0.5000] | [0.1500, 0.3000] | 0.4000 | 0.4000 | 0.3500 |
| `hybrid_1` (Class+Spatial Opt) | **0.8000** | **0.8000** | **0.7500** | **0.8000** | 0.8000 | **0.4500** | **0.8000** | **0.8000** | **0.7000** |

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_candidate --config configs/search_locked.yaml
HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False .venv/bin/pytest -v
```

## Reproduce Phase 5

Run from the project root with the local snapshots, review history, images and model cache present.

```bash
HF_HUB_OFFLINE=1 MPLBACKEND=Agg .venv/bin/python -m src.ablation_study
```

This command checks input digests and review coverage, reads the six saved rankings and regenerates the two CSVs, seven charts and two local contact sheets. It reads the existing development-only QuickGELU experiment. The two Markdown reports document interpretation of this snapshot. [Ablation report](results/ablation/ablation_report.md) · [Comparison CSV](results/ablation/ablation_summary.csv) · [Error analysis](results/ablation/error_analysis.md) · [Slide charts](results/ablation/charts/)

## Phase 6 · DriveSearch Web Demo

The interactive local **DriveSearch Web Demo** (`React + TypeScript + Vite` frontend + read-only `FastAPI` backend) exposes all verified Phase 1–5 artifacts without exposing private per-image review labels or modifying locked parameters:

- **Backend ([backend/app.py](backend/app.py), [backend/store.py](backend/store.py)):** Verifies SHA-256 digests of `configs/search_locked.yaml`, `parameter_lock.json`, `manifest.csv`, and all 6 candidate ranking CSVs at startup; serves allowlisted metadata, YOLO11n detections (`1,735` boxes), resized JPEGs, paired comparisons, official `candidate_metrics.json` tables, and all 7 Phase 5 ablation charts.
- **Frontend ([frontend/src/](frontend/src/)):** Four views — **Search Explorer** (default `v1`, 6 methods, EN/VI query support, Combined/BDD100K/Wikimedia filtering, Top `5/10/20`, Grid/List, YOLO bounding-box modal inspector), **Algorithm Comparison**, **Research Dashboard** (`200` total, `40` dev, `160` candidate, `89` reviewed, `71` pending, `200/200` verified, `1,735` detections, `6` methods, `7` ablation charts, preserving `v1` as **Locked Primary Method** and `hybrid_1` as **Best Observed Candidate Performance**), and **Dataset Explorer** (`200` frames). Supports **EN / VI**, **Dark / Light mode**, and **Desktop / Mobile** responsive layouts.
- **Guide & Launcher:** [DEMO_GUIDE.md](DEMO_GUIDE.md) · [scripts/run_demo.sh](scripts/run_demo.sh)

```bash
# Build frontend & launch local Web Demo (Frontend: http://127.0.0.1:5173 | Backend: http://127.0.0.1:8000)
bash scripts/run_demo.sh --build
```

## Final Verification & Author Declaration

Run all four project validators and the complete automated test suite from the project root:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_dataset
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_features
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_search
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_candidate --config configs/search_locked.yaml
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_submission
HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False .venv/bin/pytest -v
```

### Khai báo tác giả & công cụ hỗ trợ (Lab Compliance)
- **Tác giả chịu trách nhiệm dự án:** **Hoàng Quảng Quyền** (`MSHV: 2A202603082` · GitHub: [`quyenhoang0712`](https://github.com/quyenhoang0712)).
- **Công cụ & mô hình thị giác sử dụng:** OpenAI **CLIP ViT-B/32** (`open_clip`), Ultralytics **YOLO11n**, React + TypeScript + Vite và FastAPI.
- **Công cụ AI hỗ trợ phát triển & đánh giá:** Dự án sử dụng công cụ AI hỗ trợ lập trình, viết unit tests, rà soát tài liệu và tạo bộ sàng lọc sơ bộ (`AI-assisted review`) cho 89 ảnh candidate Mode B2. Toàn bộ 40 ảnh development được đánh giá mù trực tiếp qua Gradio, và toàn bộ 89 nhãn candidate Mode B2 được tác giả **Hoàng Quảng Quyền** trực tiếp kiểm tra, đối chiếu và xác nhận cuối cùng (`HUMAN_VERIFIED`; 71 ảnh ngoài Pooled Top-20 giữ trạng thái `Pending`; lịch sử kiểm chứng lưu truy vết trong `evaluation/private/history/`).
