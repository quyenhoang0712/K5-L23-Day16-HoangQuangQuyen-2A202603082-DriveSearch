# DriveSearch (`Day16-DriveSearch`)

**AI20K L2-L3 · Lớp K5-L23 · Day 16 — Đề B:** *Tìm tình huống hiếm từ mô tả bằng ngôn ngữ tự nhiên* (Truy hồi hình ảnh theo ngữ nghĩa trong bối cảnh giao thông).

- **Nhóm:** `03082` · **Thành viên (3):** Hoàng Quảng Quyền (`2A202603082`), Hồ Đăng Mạnh (`2A202603092`), Phạm Gia Bách (`2A202603085`) · **GitHub:** [`quyenhoang0712`](https://github.com/quyenhoang0712)
- **Báo cáo nộp bài chính thức Đề B:** **[B/README.md — Báo cáo nộp bài Đề B (Nhóm 03082)](B/README.md)** · [B/submission.json](B/submission.json) · [B/data_manifest.csv](B/data_manifest.csv) · [B/evidence/selected.csv](B/evidence/selected.csv)

Câu truy vấn mục tiêu là **“A person next to a car”** (*“Người ở cạnh ô tô”*). **V1 Class Search** là phương pháp chính được lựa chọn theo quy tắc đăng ký trước trên 40 ảnh Development và đã được khóa cấu hình (`parameters_locked: true`). Trên kho Candidate gồm 160 ảnh, **V1** đạt **0.80 / 0.70 / 0.60** lần lượt tại `P@5 / P@10 / P@20`. **Hybrid 1** (`Class + Spatial`) đạt **0.80 / 0.80 / 0.75** — kết quả cao nhất quan sát được trên Combined Candidate theo cùng thứ tự ưu tiên. Đánh giá Candidate bao phủ 89 ảnh duy nhất trong tập gộp Top-20 xuyên miền (`HUMAN_VERIFIED` bởi **Hoàng Quảng Quyền**; 71 ảnh Candidate ngoài Top-20 giữ trạng thái `Pending`). [Báo cáo kỹ thuật](REPORT.md) · [Báo cáo Ablation Study (Phase 5)](results/ablation/ablation_report.md) · [Hướng dẫn Web Demo](DEMO_GUIDE.md)

## Môi trường & Bộ dữ liệu

- **Phần cứng / Hệ điều hành:** macOS ARM64 (Apple M1, 8GB RAM), Python 3.12.16, Apple MPS với cơ chế tự động chuyển về CPU fallback (không dùng CUDA).
- **Bộ dữ liệu chính thức (`seed = 82`, 200 ảnh, `537.924 MB`, `200/200 VERIFIED_OFFICIAL`):**
  - **100** ảnh từ `BDD100K_Day16_100_images.zip` (`20` ảnh Development từ `train`, `80` ảnh Candidate từ `val`; giấy phép `BDD100K License`). Đã xác minh mã băm (`100/100` khớp SHA-256 và split) đối chiếu với **Dataset Ninja BDD100K-10K** (`datasetninja.com/bdd100k-10k`) và kho lưu trữ chính thức Berkeley **`dl.yf.io/bdd100k/bdd100k_images_10k.zip`** (`14/100` ảnh cũng trùng trong `bdd100k_images_100k.zip`).
  - **100** ảnh từ `images.zip`, xác minh mã băm (`100/100` khớp SHA-1 và giấy phép) qua Wikimedia Commons API chính thức (`20` Development, `80` Candidate; giấy phép `CC BY*`, `CC BY-SA*`, `CC0`, `Public domain`).
  - Hồ sơ truy xuất nguồn gốc lưu tại `data/metadata/provenance.csv` và `results/provenance_verification.json` (`src/verify_provenance.py`).
  - **28** ảnh bị cách ly trong `data/quarantine/images/` (`data/metadata/quarantine_manifest.csv`): gồm 26 ảnh tranh vẽ/tem/lưu trữ lịch sử/cắt lặp/chân dung ngoài đường giao thông và 2 ảnh dư vượt ngưỡng 200 ảnh.

## Cấu trúc dự án

```text
Day16-DriveSearch/
├── B/                             # Thư mục nộp bài chính thức Đề B (schema day16-codex-v1, Nhóm 03082)
│   ├── README.md                  # Báo cáo nhóm Đề B hoàn chỉnh (Nhóm 03082 · 3 thành viên)
│   ├── submission.json            # Cấu hình thực nghiệm (baseline V1 & proposed Hybrid 1 seed=null; split seed=82, K=20)
│   ├── data_manifest.csv          # 200 bản ghi ảnh đã xác minh (40 dev / 160 pool, SHA-256 & bản quyền)
│   └── evidence/selected.csv      # 40 dòng minh chứng Top-20 đã xác nhận (baseline=12/20, proposed=15/20)
├── configs/
│   ├── experiment.yaml            # Cấu hình tổng quát Phase 3.2 cho dữ liệu & trích xuất đặc trưng
│   ├── search.yaml                # Cấu hình Baseline V1–V4 ban đầu
│   └── search_locked.yaml         # Cấu hình 6 phương pháp đã khóa cho đánh giá Candidate
├── data/
│   ├── development/images/        # 40 ảnh giao thông Development (20 BDD100K + 20 Wikimedia) [gitignored]
│   ├── candidate/images/          # 160 ảnh giao thông Candidate (80 BDD100K + 80 Wikimedia) [gitignored]
│   ├── quarantine/images/         # 28 ảnh loại/dư [gitignored]
│   └── metadata/
│       ├── manifest.csv           # 200 ảnh chính thức (SHA-256: de499892...)
│       ├── manifest.sha256        # Mã kiểm tra toàn vẹn metadata bất biến
│       ├── sources.csv            # Nguồn ảnh + nhóm video_or_series_group chống rò rỉ
│       ├── licenses.csv           # Giấy phép theo nguồn & thông tin tác giả đã xác minh
│       ├── split_manifest.csv     # Kết quả chia tập với seed = 82
│       ├── duplicate_report.csv   # Kiểm tra trùng lặp SHA-256 & pHash
│       └── quarantine_manifest.csv
├── evaluation/
│   ├── development_review.csv     # Nhãn đánh giá mù cục bộ 40/40 ảnh (gitignored)
│   └── relevance_guideline.md     # Tiêu chí trực quan độc lập với điểm số thuật toán
├── features/
│   ├── image_embeddings.npy       # Ma trận embedding CLIP ViT-B/32 chuẩn hóa L2 (200, 512) float32
│   ├── image_index.csv            # Chỉ mục dòng khớp với manifest.csv
│   └── detections.json            # Dự đoán YOLO11n (1.735 Bounding Box trên 6 lớp mục tiêu)
├── results/
│   ├── qc_phase32/                # Báo cáo QC & contact sheet Development trước kiểm định
│   ├── development/               # Xếp hạng V1–V4 ban đầu và kết quả Precision Phase 4.1
│   ├── optimization/              # Kết quả thử nghiệm, phân tích nguồn, tổng kết & Top-10 sheets
│   ├── candidate/                 # 6 bảng xếp hạng đóng băng, biên nhận ranking & metrics chính thức
│   ├── ablation/                  # Đối chứng A–F, phân tích lỗi, biểu đồ & contact sheets cục bộ
│   ├── dataset_summary.json
│   ├── validation_report.json
│   ├── feature_summary.json
│   ├── model_info.json
│   └── feature_validation.json
├── backend/                       # FastAPI REST server chế độ chỉ đọc & phục vụ SPA
├── frontend/                      # Mã nguồn Web Demo React 19 + TypeScript + Vite
├── scripts/run_demo.sh            # Script khởi chạy đồng thời Backend + Frontend
├── DEMO_GUIDE.md                  # Hướng dẫn sử dụng & kiểm tra Web Demo (Phase 6)
├── REPORT.md                      # Báo cáo kỹ thuật chi tiết toàn bộ quy trình thực nghiệm
├── src/
│   ├── prepare_phase32_dataset.py # QC, cách ly, phân nhóm, chia tập & thay thế manifest
│   ├── validate_dataset.py        # Bộ kiểm tra toàn vẹn dữ liệu độc lập nguồn
│   ├── extract_clip.py / extract_yolo.py / build_index.py / validate_features.py
│   ├── class_search.py / semantic_search.py / spatial_search.py / hybrid_search.py / search_engine.py / validate_search.py
│   ├── review_app.py / optimize_search.py / final_development.py / candidate_evaluation.py / ablation_study.py
│   └── prepare_submission_b.py / validate_submission.py
└── tests/                         # Bộ kiểm thử đơn vị & tích hợp (dataset, search, evaluation, ablation, submission, web demo)
```

## Đánh giá thủ công & Tái lập Phase 4.2

Sử dụng môi trường Python 3.12 của dự án cùng bộ dữ liệu và trọng số mô hình cache cục bộ. Bộ nhãn Development hiện có **13 Positive, 22 Negative, 4 Uncertain, 1 Outside Scope, 0 Pending**. Công cụ đánh giá hỗ trợ tra cứu theo mã ảnh chính xác và lọc **Uncertain only**. Các thao tác tìm kiếm, lọc và điều hướng đều ở chế độ chỉ đọc; bấm nút đánh giá hoặc phím tắt số sẽ lưu quyết định tức thì và nút Undo giúp khôi phục quyết định ngay trước đó.

```bash
source .venv/bin/activate
export HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False
python -m src.review_app --config configs/search.yaml --host 127.0.0.1 --port 7861
```

Sau khi đánh giá, chạy các lệnh sau từ thư mục gốc. Bộ đánh giá chỉ tính Precision chính thức cho các Top-K đã xác minh hoàn toàn và tính khoảng cận `[lower, upper]` cho phần còn lại; nhãn `Outside Scope` chiếm một vị trí xếp hạng và đóng góp 0 mẫu đúng. Bộ tối ưu đọc Baseline đã lưu, chạy giao thức hữu hạn trên Development và xuất các trang liên hệ Top-10 để kiểm tra hậu nghiệm.

```bash
python -m src.evaluate_development
python -m src.optimize_search --protocol configs/optimization.yaml
python -m src.validate_dataset
python -m src.validate_features
python -m src.validate_search
python -m pytest -q
```

5 câu prompt tiếng Anh, vector ensemble trung bình, 6 điểm lưới trọng số Hybrid và quy tắc phá vỡ đồng hạng được quy định trong [giao thức thực nghiệm](configs/optimization.yaml). Câu prompt V2 ban đầu và bộ trọng số V4 ban đầu được giữ làm đối chứng tách biệt. Chỉ số và mã kiểm tra băm nằm tại [tổng kết tối ưu hóa](results/optimization/optimization_summary.json). Kết quả Precision theo nguồn dữ liệu và các ví dụ minh họa nằm trong [phân tích lỗi](results/optimization/error_analysis.md).

## Phase 4.3 · Đánh giá Development cuối cùng & Bản nháp khóa tham số

Lượt chạy lại 6 phương pháp chọn **V1 Class Search**. Cả `V1`, `V3` và cấu hình Hybrid tối ưu đều đạt cận dưới `P@10 = 0.80`; `V1` thắng tiêu chí phụ `P@5` với 4 mẫu Positive được xác nhận trong 5 vị trí đầu tiên. Trên Development, BDD100K có `0/20` mẫu Positive xác nhận và Wikimedia Commons có `13/20`. Đánh giá Candidate được thực hiện ở Phase 4.4. [Tổng kết lựa chọn và cả 6 phương pháp](results/optimization/final_model_selection.md)

Kiểm tra ghép cặp kiến trúc đã mã hóa lại 40 ảnh Development và 2 câu prompt bằng cả `GELU` và `QuickGELU`. Với câu prompt V2 tối ưu, 7/10 ID đầu tiên trùng nhau và khoảng cận `P@10` dịch chuyển từ `[0.50, 0.70]` sang `[0.60, 0.80]`; `P@10` của V2 ban đầu đổi từ `0.10` thành `0.00`. Bản nháp giữ lại `GELU` để bảo toàn tính nhất quán với các phép đối chứng đã đăng ký, trong khi `QuickGELU` phản ánh kiến trúc huấn luyện gốc của checkpoint. [Kiểm định kỹ thuật](results/optimization/technical_audit.md)

Tái lập các tệp JSON kết quả Phase 4.3 từ bộ nhãn Development hiện tại và trọng số mô hình cục bộ:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m src.final_development --config configs/search_final.yaml
```

Bản nháp ghi nhận `seed = 82`, mã băm của cả hai checkpoint mô hình, câu prompt, tiền xử lý, ngưỡng cắt, trọng số Hybrid, quy tắc đồng hạng và chính sách đánh giá. Bản nháp lịch sử này có trước bước khóa tham số chính thức Phase 4.4; mọi thay đổi kiến trúc CLIP yêu cầu tạo lại đồng bộ cache embedding ảnh và văn bản trước khi đánh giá Candidate. [Cấu hình tìm kiếm](configs/search_final.yaml) · [Bản nháp & checksums](results/optimization/parameter_lock_draft.json) · [Kết quả & xếp hạng cuối cùng](results/optimization/final_development_metrics.json)

---

### Phase 4.4 — Khóa tham số & Đánh giá độc lập trên Candidate (`HUMAN_VERIFIED`)

Phase 4.4 chính thức khóa cấu hình `v1` + `GELU` (`parameters_locked: true`, phương pháp chính `v1`), chạy độc lập cả 6 phương pháp tìm kiếm trên **160 ảnh Candidate** (`80 BDD100K + 80 Wikimedia Commons`, `seed = 82`), hoàn tất đánh giá theo phạm vi **Mode B2 — Pooled Top-20 xuyên miền** (**89 ảnh duy nhất**) và ghi nhận xác nhận cuối cùng của người đánh giá trên tập quyết định có sự hỗ trợ của AI:

- **Người xác nhận cuối cùng:** **Hoàng Quảng Quyền** (`MSHV: 2A202603082`) — Trạng thái: `HUMAN_VERIFIED`
- **Nhãn chuẩn chính thức & Lịch sử kiểm chứng:**
  - Nhãn Candidate chính thức: `evaluation/private/candidate_review.csv` (`89 REVIEWED` trong Mode B2: **32 Positive, 52 Negative, 5 Uncertain, 0 Outside Scope**; `71` ảnh Candidate ngoài Top-20 giữ trạng thái `PENDING_USER_REVIEW`).
  - Bản lưu chụp nhãn ban đầu & chuỗi xác nhận: `evaluation/private/history/` (`candidate_review_initial_pending.csv`, `candidate_ai_review_initial.csv`, `human_confirmation_record.json`).
  - Cấu hình đã khóa & biên nhận khóa: [configs/search_locked.yaml](configs/search_locked.yaml) · [results/optimization/parameter_lock.json](results/optimization/parameter_lock.json)
  - Bảng xếp hạng & metrics Candidate: `results/candidate/ranking_{v1,v2,v3,v4,prompt_4,hybrid_1}.csv` · [candidate_metrics.json](results/candidate/candidate_metrics.json)

#### Kết quả đánh giá Candidate chính thức (`POOLED_TOP_20_CROSS_DOMAIN` — 89 ảnh đã xác minh)

> [!NOTE]
> `Recall@K` và `mAP` bị vô hiệu theo chính sách (`PROHIBITED_WITHOUT_FULL_160_GROUND_TRUTH`) do mới đánh giá 89 ảnh gộp Top-20 xuyên suốt Combined, BDD100K và Wikimedia Commons thay vì toàn bộ 160 ảnh Candidate. Các ô có dạng `[cận dưới, cận trên]` phản ánh ảnh `Uncertain` nằm trong Top-K.

| Phương pháp | Combined P@5 | Combined P@10 | Combined P@20 | BDD100K P@5 | BDD100K P@10 | BDD100K P@20 | Wikimedia P@5 | Wikimedia P@10 | Wikimedia P@20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1` (Phương pháp chính đã khóa)** | **0.8000** | 0.7000 | 0.6000 | 0.4000 | 0.4000 | 0.3500 | **0.8000** | 0.6000 | 0.6500 |
| `v2` (CLIP Ban đầu) | 0.0000 | [0.2000, 0.3000] | [0.1500, 0.2500] | 0.0000 | [0.2000, 0.3000] | [0.1500, 0.2500] | 0.2000 | 0.2000 | [0.3500, 0.4000] |
| `v3` (Spatial Search) | 0.6000 | 0.4000 | [0.6000, 0.6500] | **0.8000** | **0.9000** | **0.4500** | 0.4000 | 0.5000 | [0.5000, 0.5500] |
| `v4` (Hybrid Ban đầu) | **0.8000** | 0.7000 | 0.7000 | **0.8000** | 0.8000 | **0.4500** | 0.4000 | 0.5000 | [0.5500, 0.6000] |
| `prompt_4` (CLIP Tối ưu) | [0.4000, 0.6000] | [0.5000, 0.6000] | [0.3500, 0.4000] | [0.6000, 0.8000] | [0.3000, 0.5000] | [0.1500, 0.3000] | 0.4000 | 0.4000 | 0.3500 |
| `hybrid_1` (Class+Spatial Tối ưu) | **0.8000** | **0.8000** | **0.7500** | **0.8000** | 0.8000 | **0.4500** | **0.8000** | **0.8000** | **0.7000** |

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_candidate --config configs/search_locked.yaml
HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False .venv/bin/pytest -v
```

## Tái lập Phase 5 (Ablation Study)

Chạy từ thư mục gốc của dự án khi có đủ snapshot, lịch sử đánh giá, ảnh và cache mô hình cục bộ:

```bash
HF_HUB_OFFLINE=1 MPLBACKEND=Agg .venv/bin/python -m src.ablation_study
```

Lệnh trên kiểm tra chữ ký SHA-256 đầu vào và độ phủ đánh giá, đọc 6 bảng xếp hạng đã khóa rồi tái tạo 2 bảng CSV, 7 biểu đồ PNG và 2 contact sheets cục bộ; đồng thời đọc lại kết quả thực nghiệm QuickGELU trên Development. Hai báo cáo Markdown đi kèm diễn giải chi tiết toàn bộ số liệu của snapshot này. [Báo cáo Ablation](results/ablation/ablation_report.md) · [Bảng so sánh CSV](results/ablation/ablation_summary.csv) · [Phân tích lỗi](results/ablation/error_analysis.md) · [Biểu đồ trình chiếu](results/ablation/charts/)

## Phase 6 · Ứng dụng DriveSearch Web Demo

Ứng dụng web cục bộ **DriveSearch Web Demo** (`React + TypeScript + Vite` cho Frontend và `FastAPI` chế độ chỉ đọc cho Backend) trình diễn đầy đủ kết quả đã xác minh từ Phase 1–5 mà không làm lộ nhãn đánh giá riêng tư theo từng ảnh hoặc thay đổi tham số đã khóa:

- **Backend ([backend/app.py](backend/app.py), [backend/store.py](backend/store.py)):** Kiểm tra SHA-256 của `configs/search_locked.yaml`, `parameter_lock.json`, `manifest.csv` và cả 6 file xếp hạng Candidate ngay lúc khởi động; phục vụ metadata an toàn, 1.735 Bounding Box của YOLO11n, ảnh JPEG thu gọn, đối chiếu từng cặp thuật toán, bảng số liệu chính thức từ `candidate_metrics.json` và đủ 7 biểu đồ Ablation Study.
- **Frontend ([frontend/src/](frontend/src/)):** Bốn phân hệ — **Search Explorer** (mặc định `v1`, 6 phương pháp, hỗ trợ câu truy vấn Anh/Việt, lọc nguồn `Combined` / `BDD100K` / `Wikimedia Commons`, `Top 5/10/20`, chế độ Lưới/Danh sách, cửa sổ chi tiết kèm Bounding Box YOLO), **Algorithm Comparison**, **Research Dashboard** (`200` tổng số ảnh, `40` dev, `160` candidate, `89` đã đánh giá, `71` pending, `200/200` xác minh nguồn gốc, `1.735` phát hiện YOLO, `6` phương pháp, `7` biểu đồ ablation; giữ rõ `v1` là **Locked Primary Method** và `hybrid_1` là **Best Observed Candidate Performance**), và **Dataset Explorer** (`200` ảnh). Hỗ trợ chuyển ngữ **EN / VI**, giao diện **Dark / Light** và tương thích **Desktop / Mobile**.
- **Tài liệu & Script khởi chạy:** [DEMO_GUIDE.md](DEMO_GUIDE.md) · [scripts/run_demo.sh](scripts/run_demo.sh)

```bash
# Build Frontend và khởi chạy Web Demo cục bộ (Frontend: http://127.0.0.1:5173 | Backend: http://127.0.0.1:8000)
bash scripts/run_demo.sh --build
```

## Kiểm tra cuối & Khai báo công cụ hỗ trợ

Chạy toàn bộ 5 validators của dự án và bộ kiểm thử tự động `pytest` từ thư mục gốc:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_dataset
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_features
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_search
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_candidate --config configs/search_locked.yaml
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_submission
HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False .venv/bin/pytest -v
```

### Khai báo nhóm thực hiện & công cụ hỗ trợ (Lab Compliance)
- **Nhóm `03082` (Lớp K5-L23):**
  - **Hoàng Quảng Quyền** (`MSHV: 2A202603082` · GitHub: [`quyenhoang0712`](https://github.com/quyenhoang0712)): Phát triển pipeline xử lý dữ liệu, triển khai các phương pháp tìm kiếm, chạy thực nghiệm, tích hợp Web Demo, quản lý mã nguồn và tổng hợp kết quả.
  - **Hồ Đăng Mạnh** (`MSHV: 2A202603092`): Tìm kiếm, thu thập dữ liệu hình ảnh giao thông và trực tiếp đánh giá thủ công ảnh theo tiêu chí xác minh của nhóm.
  - **Phạm Gia Bách** (`MSHV: 2A202603085`): Tìm kiếm, thu thập dữ liệu hình ảnh giao thông và trực tiếp đánh giá thủ công ảnh theo tiêu chí xác minh của nhóm.
- **Công cụ & mô hình thị giác sử dụng:** OpenAI **CLIP ViT-B/32** (`open_clip`), Ultralytics **YOLO11n**, React + TypeScript + Vite và FastAPI.
- **Công cụ AI hỗ trợ phát triển & đánh giá:** Dự án sử dụng công cụ AI hỗ trợ lập trình, viết unit tests, rà soát tài liệu và tạo bộ sàng lọc sơ bộ (`AI-assisted review`) cho 89 ảnh Candidate Mode B2. Toàn bộ 40 ảnh Development được đánh giá mù trực tiếp qua Gradio, và toàn bộ 89 nhãn Candidate Mode B2 được **Hoàng Quảng Quyền** trực tiếp kiểm tra, đối chiếu và xác nhận cuối cùng (`HUMAN_VERIFIED`; 71 ảnh ngoài Pooled Top-20 giữ trạng thái `Pending`; lịch sử kiểm chứng lưu truy vết trong `evaluation/private/history/`).
