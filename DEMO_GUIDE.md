# Hướng dẫn sử dụng DriveSearch Web Demo

**Phase 6** cung cấp giao diện web cục bộ hoạt động ở chế độ chỉ đọc (read-only), xây dựng trên nền tảng **React 19 + TypeScript + Vite** (`frontend/`) và **FastAPI** (`backend/`), phục vụ trực tiếp các bảng xếp hạng đã đóng băng, Bounding Box, metadata, 7 biểu đồ Ablation Study và các chỉ số Precision@K chính thức từ Phase 1–5 mà không làm thay đổi dataset, tham số đã khóa hoặc nhãn đánh giá.

---

## 1. Khởi chạy nhanh

Chạy script khởi động thống nhất từ thư mục gốc của dự án `Day16-DriveSearch`:

```bash
bash scripts/run_demo.sh
```

Hoặc ép build lại bản production của Frontend trước khi khởi chạy:

```bash
bash scripts/run_demo.sh --build
```

- **Địa chỉ Frontend (Vite dev + proxy `/api`):** `http://127.0.0.1:5173`
- **Địa chỉ Backend (FastAPI + giao diện đã build):** `http://127.0.0.1:8000`

Nhấn `Ctrl+C` trong Terminal để dừng đồng thời cả hai dịch vụ.

---

## 2. Chức năng & Điều hướng chính

Thanh công cụ phía trên luôn hiển thị:
- **Chỉ báo trạng thái cục bộ** (`Local engine` / `Máy cục bộ`)
- **Chuyển đổi ngôn ngữ (`EN` / `VI`):** Dịch trực tiếp nhãn giao diện, tiêu đề biểu đồ, thuật ngữ phương pháp và tự động đồng bộ câu truy vấn chuẩn (`"A person next to a car"` ↔ `"Người ở cạnh ô tô"`).
- **Chuyển đổi giao diện Sáng / Tối (`Dark` / `Light`):** Đồng bộ biến màu CSS và thẻ `<meta name="color-scheme">` của trình duyệt.
- **Menu đáp ứng trên di động:** Thu gọn thành ngăn kéo điều hướng bên trái khi chiều rộng màn hình nhỏ hơn `960px`.

### Trang 1 · Search Explorer (`#search` — Khám phá tìm kiếm)
- **Phương pháp mặc định đã khóa:** `V1 Class Search` (`v1`), hỗ trợ chuyển nhanh giữa toàn bộ **6 phương pháp đã khóa** (`v1`, `v2`, `v3`, `v4`, `prompt_4`, `hybrid_1`).
- **Bộ lọc nguồn dữ liệu:** `All sources` (`Combined` — 160 ảnh Candidate), `BDD100K` (80 ảnh), `Wikimedia Commons` (80 ảnh).
- **Ngưỡng kết quả:** `Top 5`, `Top 10`, `Top 20`.
- **Kiểu hiển thị:** Dạng lưới (`Grid`) và dạng danh sách (`List`).
- **Tuân thủ giao thức đã khóa:** Chỉ thực thi truy vấn tình huống được đánh giá trong nghiên cứu (`"A person next to a car"` / `"Người ở cạnh ô tô"`); các truy vấn tự do ngoài phạm vi sẽ hiển thị thông báo kèm nút khôi phục nhanh thay vì tự suy diễn điểm xếp hạng mới.
- **Phím tắt:** Nhấn `/` khi con trỏ nằm ngoài ô nhập để đưa tiêu điểm nhanh vào thanh tìm kiếm.

### Cửa sổ chi tiết ảnh (Frame Inspector Modal)
Nhấn vào bất kỳ thẻ ảnh nào hoặc ảnh minh họa ở đầu trang (`BDD100K ↗`) để mở **Cửa sổ chi tiết khung hình**:
- Xem ảnh độ phân giải lớn (`/api/media/{id}?size=detail`).
- Bật/tắt **Bounding Box của YOLO11n** (`Bounding boxes` / `Khung nhận diện`), phân biệt màu giữa `person` (xanh lơ) và các lớp phương tiện (`car`, `truck`, `bus`, `motorcycle`, `bicycle` màu hổ phách) kèm độ tin cậy từng khung.
- Xem đầy đủ metadata cho phép công khai: kích thước ảnh, tập dữ liệu (`development` / `candidate`), trạng thái xác minh nguồn gốc (`VERIFIED_OFFICIAL`), phương pháp, điểm truy hồi, thứ hạng / thứ hạng tổng hợp, điểm không gian (với Spatial/Hybrid), tác giả, liên kết giấy phép và đường dẫn nguồn chính thức.
- Danh sách độ tin cậy chi tiết theo từng đối tượng do YOLO11n phát hiện.

### Trang 2 · Algorithm Comparison (`#compare` — So sánh thuật toán)
- Đối chiếu song song hai phương pháp bất kỳ trong 6 phương pháp đã khóa trên cùng nguồn dữ liệu (`Combined`, `BDD100K`, `Wikimedia Commons`) ở mức `Top 5`, `Top 10` hoặc `Top 20`.
- Hiển thị chênh lệch `Precision@K` theo cặp (điểm phần trăm `pp` và phần trăm tương đối `%`) kèm cận `[min, max]` nhất quán được tính qua [precision_change.py](src/precision_change.py) khi xuất hiện nhãn `Uncertain`.

### Trang 3 · Research Dashboard (`#research` — Bảng nghiên cứu)
Đọc trực tiếp từ [dataset_summary.json](results/dataset_summary.json), [feature_summary.json](results/feature_summary.json), [provenance_verification.json](results/provenance_verification.json) và [candidate_metrics.json](results/candidate/candidate_metrics.json):
- **Thống kê toàn bộ thực nghiệm:**
  - Tổng số ảnh: **200** (`40` Development, `160` Candidate)
  - Tập Candidate đã đánh giá: **89** (`71` ảnh `Pending` ngoài Pooled Top-20)
  - Xác minh nguồn gốc: **200/200**
  - Số phát hiện YOLO: **1,735**
  - Số phương pháp truy hồi: **6**
  - Số biểu đồ Ablation Study: **7** (hỗ trợ nhấn phóng to trong hộp thoại)
- **Định danh chính thức:** Giữ nguyên **`V1 Class Search`** là **Locked Primary Method** và **`Hybrid 1 Class + Spatial`** là **Best Observed Candidate Performance · Combined** (`P@5 = 0.80`, `P@10 = 0.80`, `P@20 = 0.75`).

### Trang 4 · Dataset Explorer (`#dataset` — Khám phá dữ liệu)
- Duyệt phân trang toàn bộ **200** ảnh chính thức (`12` ảnh mỗi trang).
- Lọc theo nguồn (`All sources`, `BDD100K`, `Wikimedia Commons`) và tập (`All splits`, `Development`, `Candidate`).
- Nhấn vào từng ảnh để xem Bounding Box, độ phân giải, giấy phép và thông tin tác giả.

---

## 3. Lệnh kiểm thử

Chạy bộ test API Backend, build TypeScript/Vite Frontend, toàn bộ 5 validators và bộ kiểm thử `pytest`:

```bash
npm --prefix frontend run build
HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False .venv/bin/pytest -v
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_dataset
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_features
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_search
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_candidate --config configs/search_locked.yaml
HF_HUB_OFFLINE=1 .venv/bin/python -m src.validate_submission
```

---

## 4. Nhóm thực hiện & Khai báo công cụ hỗ trợ

- **Dự án:** DriveSearch (`Day16-DriveSearch`) — **Nhóm `03082`** (Lớp `K5-L23`)
- **Thành viên (3):** **Hoàng Quảng Quyền** (`2A202603082`), **Hồ Đăng Mạnh** (`2A202603092`), **Phạm Gia Bách** (`2A202603085`) · **GitHub:** [`quyenhoang0712`](https://github.com/quyenhoang0712)
- **Báo cáo nhóm nộp bài Đề B:** [B/README.md](B/README.md)
- **Mô hình & công cụ hỗ trợ:** Dữ liệu đặc trưng và Bounding Box được trích xuất ngoại tuyến bằng **YOLO11n** (`1,735` phát hiện) và **CLIP ViT-B/32** (`open_clip`); các công cụ AI hỗ trợ lập trình và sàng lọc sơ bộ được sử dụng trong quá trình phát triển và tiền đánh giá kèm bước kiểm tra, đối chiếu và xác nhận cuối cùng (`HUMAN_VERIFIED`).
