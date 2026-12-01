# Day16-DriveSearch · Báo cáo kỹ thuật tổng hợp

- **Dự án:** DriveSearch (`Day16-DriveSearch`) — *Tìm tình huống hiếm từ mô tả bằng ngôn ngữ tự nhiên trong bối cảnh giao thông* (AI20K L2-L3 · Lớp K5-L23 · Day 16 · Đề B)
- **Nhóm thực hiện:** **Nhóm `03082`** (`3` thành viên: **Hoàng Quảng Quyền** — `2A202603082`, **Hồ Đăng Mạnh** — `2A202603092`, **Phạm Gia Bách** — `2A202603085`) · **GitHub:** [`quyenhoang0712`](https://github.com/quyenhoang0712)
- **Báo cáo nhóm nộp bài Đề B:** [B/README.md](B/README.md) · [B/submission.json](B/submission.json) · [B/data_manifest.csv](B/data_manifest.csv) · [B/evidence/selected.csv](B/evidence/selected.csv)

---

## 1. Sao lưu bộ dữ liệu cũ & Kiểm tra kho lưu trữ mới

- **Sao lưu COCO v1 ban đầu:** Toàn bộ bản chụp bộ dữ liệu COCO v1 trước đây (`data/development/images`, `data/candidate/images`, `data/hold/images`, `data/metadata`, `features`, `evaluation`, `results`, `configs`) được sao lưu trước khi thay thế dữ liệu để bảo toàn kết quả thực nghiệm ban đầu; trọng số mô hình và mã nguồn Search Engine V1–V4 được giữ nguyên.
- **Kiểm tra hai tệp nén nguồn (giải nén kiểm định trong `data/staging/`):**
  1. `BDD100K_Day16_100_images.zip`: Gồm **100** ảnh JPEG (`1280x720`), đi kèm `LICENSE.md` (`BDD100K License`, UC Berkeley / Regents), `SOURCE_README.md`, `manifest.csv` (`20` ảnh `train` -> `development`, `80` ảnh `val` -> `candidate`), và `selection_report.json`.
  2. `images.zip`: Gồm **128** ảnh `wiki_*.jpg` (`112` JPEG, `16` MPO; độ phân giải `604–8368 x 426–7003`) chưa kèm tệp metadata văn bản bên trong. Thay vì suy đoán nguồn gốc từ tên file, cả 128 ảnh được truy vấn đối chiếu qua **Wikimedia Commons API** (`https://commons.wikimedia.org/w/api.php`), đạt **128 / 128 (100%) khớp mã băm SHA-1** và xác minh đầy đủ thông tin giấy phép Creative Commons / CC0 / Public Domain (`CC BY-SA 4.0: 30`, `CC BY 2.0: 19`, `CC0: 18`, `CC BY-SA 3.0: 17`, `CC BY 4.0: 12`, `Public domain: 12`, `CC BY-SA 2.0: 9`, `CC BY 3.0: 8`, `CC BY 3.0 de: 1`, `CC BY-SA 3.0 it: 1`, `CC BY-SA 2.5: 1`).

---

## 2. Kiểm soát chất lượng (QC), Khử trùng lặp & Cách ly mẫu loại

| Nguồn | Đầu vào | Ảnh hỏng | Loại theo QC | Loại trùng lặp | Đủ điều kiện | Được chọn (Dev / Cand) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BDD100K** (`BDD100K_Day16_100_images.zip`) | 100 | 0 | 0 | 0 | 100 | **100** (`20` / `80`) |
| **Wikimedia Commons** (`images.zip`) | 128 | 0 | 26 | 0 | 102 | **100** (`20` / `80`, cách ly `2` ảnh dư) |
| **Tổng cộng** | **228** | **0** | **26** | **0** | **202** | **200 (`40` Dev / `160` Cand)** |

- **Chính sách ảnh đêm / độ sáng thấp:** 4 ảnh lái xe ban đêm thuộc BDD100K (`mean_luminance` trong khoảng `7.4–23.0`) được kiểm tra trực quan xác nhận thấy rõ vạch đường, đèn tín hiệu và phương tiện nên được **giữ lại** (`qc_rejected = 0`).
- **26 ảnh Wikimedia bị loại theo QC (chuyển sang `data/quarantine/images/`, ghi nhận trong `data/metadata/quarantine_manifest.csv`):** Gồm 7 tranh vẽ/phác thảo/tem thư/tranh tường (`wiki_804779`, `wiki_1350613`, `wiki_1350708`, `wiki_63592977`, `wiki_66366501`, `wiki_69625802`, `wiki_112030661`), 13 ảnh tư liệu lịch sử/bảo tàng tiền kỹ thuật số, 1 ảnh cắt trùng lặp (`wiki_130087127` cắt từ `wiki_79893002`), và 5 ảnh chân dung/lễ hội ngoài bối cảnh giao thông.
- **Khử trùng lặp & Chống rò rỉ chuỗi ảnh:** Ghi nhận `0` ảnh trùng chính xác theo SHA-256, `0` ảnh gần trùng lặp theo pHash (`<= 6`; `min_intra_split_phash_distance = 10`, `min_cross_split_phash_distance = 12`), và **`0` giao cắt nhóm video/chuỗi ảnh giữa hai tập** (`BDD100K` `00e9be89` nằm trong Development; `a91b7555` [13 khung hình] & `957e6dd4` nằm trong Candidate; các chuỗi ảnh Wikimedia được gom nhóm trước khi chia tập).
- **SHA-256 của `data/metadata/manifest.csv`:** `de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b`.

---

## 3. Chạy lại trích xuất đặc trưng (Dùng trọng số Cache cục bộ, không tải lại)

Thực thi ngoại tuyến (`HF_HUB_OFFLINE=1`) sử dụng bộ trọng số đã cache sẵn trên CPU fallback (`batch_size = 4`):
- **OpenAI CLIP `ViT-B-32` (`openai`):** Ma trận kích thước `(200, 512)` kiểu `float32`, chuẩn L2 `[1.0, 1.0]`, `0` giá trị NaN/Inf, thời gian suy luận `29.4584s` (`embeddings_sha256: 9032cd2e...`).
- **YOLO11n (`yolo11n.pt`):** Phát hiện **`1,735` Bounding Box** trên toàn bộ 200 ảnh (`person: 804`, `car: 788`, `truck: 62`, `bus: 47`, `motorcycle: 17`, `bicycle: 17`), thời gian suy luận `27.4689s` (`detections_sha256: aaa5835a...`).
- **Kết quả `validate_features`:** `passed: true`, `errors: []`.

---

## 4. Kết quả Search Engine Phase 3 trên tập Development mới (40 ảnh)

Câu truy vấn: `"A person next to a car"` (`parameters_locked: false`, `evaluation/development_review.csv` đặt lại trạng thái `PENDING_USER_REVIEW` cho cả 40 ảnh trước khi đánh giá mù):

| Phương pháp | Khoảng điểm `[min, max]` | Trung bình | Top-5 Image ID (`development`) |
| --- | --- | ---: | --- |
| **V1 (Class Baseline)** | `[0.0000, 2.8848]` | `1.8732` | `wiki_174599088, wiki_79893214, wiki_28238573, wiki_103576519, wiki_38344356` |
| **V2 (CLIP Semantic)** | `[0.1951, 0.2948]` | `0.2353` | `334a5532-626459bd, 92279158-82689284, 802ad4e3-9d3121d3, 5b37ba9e-511c073e, 8289fae6-8b576293` |
| **V3 (2D Spatial)** | `[0.0000, 1.0000]` | `0.3220` | `wiki_118748921, wiki_11297098, wiki_37504794, wiki_71795049, wiki_79893214` |
| **V4 (Hybrid)** | `[0.0466, 0.7512]` | `0.3811` | `wiki_71795049, wiki_118748921, wiki_200575567, wiki_79893214, wiki_38344356` |

## 5. Phase 4.1 — Công cụ đánh giá thủ công & Kiểm tra nguồn gốc ban đầu

- **Công cụ đánh giá mù Gradio ([`src/review_app.py`](src/review_app.py)):**
  - Chỉ hiển thị 40 ảnh `development` (`data/development/images/`), thể hiện `image_id`, `review_order` và thống kê tiến độ, đồng thời ẩn hoàn toàn điểm V1–V4, điểm tương đồng CLIP và Bounding Box YOLO.
  - Hỗ trợ `Positive (1)`, `Negative (2)`, `Uncertain (3)`, `Outside Scope (4)`, `Previous (←)`, `Next (→)`, `Undo (Z)`, ghi nguyên tử tự động vào `evaluation/development_review.csv` và tự khôi phục đúng vị trí `PENDING_USER_REVIEW` đầu tiên.
- **Bộ tính Precision@K trên Development ([`src/evaluate_development.py`](src/evaluate_development.py)):**
  - Chỉ tính `Precision@5`, `Precision@10` và `Precision@20` trên `development` sau khi 40/40 ảnh được đánh giá xong, và chặn tính điểm đơn trị với mọi `(method, K)` có chứa nhãn `Uncertain` (`-1`).
- **Kiểm tra nguồn gốc & máy chủ mirror ([`src/audit_provenance.py`](src/audit_provenance.py), [`results/provenance_audit.json`](results/provenance_audit.json)):**
  - Thử kết nối trực tiếp: `http://dl.yf.io/bdd100k/` trả mã HTTP `200`, trong khi `https://bdd-data.berkeley.edu/` gặp lỗi `SSLCertVerificationError`, `https://doc.bdd100k.com/license.html` không phân giải được DNS và `https://www.bdd100k.com/` quá thời gian chờ. Việc thiếu checksum archive gốc trên trang Berkeley và thiếu metadata thời tiết/khung giờ gốc được ghi nhận minh bạch cùng điều khoản phi thương mại của UC Berkeley.
  - Toàn bộ `100` ảnh Wikimedia Commons đạt kiểm tra giấy phép, URL, tác giả và mã băm SHA-1 (`100/100`, `0` lỗi).

## 6. Phase 3.3 — Xác minh nguồn gốc bằng mật mã học (`results/provenance_verification.json`, `data/metadata/provenance.csv`)

- **Trạng thái xác minh tổng thể:** **`200 / 200` `VERIFIED_OFFICIAL`** (0 ảnh chỉ đối chiếu tên file/giấy phép; toàn bộ 200 ảnh đều khớp mã băm SHA-256 hoặc SHA-1 từ nguồn chính thức).
- **Truy xuất pháp lý kỹ thuật số với tập BDD100K (`100` ảnh):**
  - **Dataset Ninja `bdd100k` (sample TAR 100K, `92,303,360` bytes, `sha256: 81044764...`):** `0 / 100` ảnh khớp SHA-256 (`train=699, val=109, test=199`).
  - **Dataset Ninja `bdd100k-10k` (sample TAR 10K, `203,448,320` bytes, `sha256: 77691a5d...`):** **`100 / 100` khớp SHA-256** và **`100 / 100` khớp split gốc**; số liệu sample (`train=679, val=86, test=189`) khớp tuyệt đối với `selection_report.json`, giải thích lý do dòng 3 của `SOURCE_README.md` ghi `"BDD100K: Images 10K"`.
  - **Kho Berkeley chính thức (`http://dl.yf.io/bdd100k/bdd100k_images_10k.zip` & `100k.zip`, `github.com/bdd100k/bdd100k`):** Trích xuất qua HTTP `Range` + CRC32 + SHA-256 khớp **`100 / 100` SHA-256 và `100 / 100` split** trong `bdd100k_images_10k.zip` (`14 / 100` ảnh cũng trùng trong `bdd100k_images_100k.zip`). Giấy phép khớp `doc/source/license.rst` (nghiên cứu phi thương mại UC Berkeley / Regents; thương mại yêu cầu thành viên BDD/BAIR Commons hoặc cấp phép OTL).
  - **Giới hạn truy cập máy chủ:** `https://bdd-data.berkeley.edu/` lỗi lệch hostname SSL và `https://doc.bdd100k.com/license.html` lỗi DNS; việc xác minh chính thức hoàn tất qua máy chủ mirror `dl.yf.io/bdd100k/` của Berkeley và `github.com/bdd100k/bdd100k`.
- **Tập Wikimedia Commons (`100` ảnh):** **`100 / 100` `VERIFIED_OFFICIAL`** (khớp SHA-1 qua API, đầy đủ `license_short`, `license_url`, `author_name`, `description_url`; `0` lỗi).

## 7. Điều khoản giấy phép & Tình trạng đánh giá

1. **Hạn chế thương mại của BDD100K:** `BDD100K License` của UC Berkeley cho phép dùng tự do cho học tập, nghiên cứu và phi lợi nhuận; sử dụng thương mại cần quyền thành viên BDD/BAIR Commons hoặc thỏa thuận UC Berkeley OTL.
2. Toàn bộ 40 ảnh Development đã được đánh giá mù hoàn chỉnh. Bản chụp Precision Phase 4.1 trước đó ghi nhận 12 Positive và 5 Uncertain; bản CSV chính thức hiện tại có **13 Positive, 22 Negative, 4 Uncertain, 1 Outside Scope, 0 Pending** (mẫu `wiki_11297098` được xác nhận thành Positive trong CSV đánh giá).

## 8. Tối ưu hóa trên tập Development

Trước khi chạy thử nghiệm, nhóm định nghĩa sẵn 5 câu prompt tiếng Anh, vector ensemble chuẩn hóa đồng trọng số và 6 cấu hình trọng số Hybrid trong `configs/optimization.yaml`. Mọi phép thử Hybrid sử dụng câu truy vấn tiếng Anh gốc. Quy tắc lựa chọn ưu tiên cận dưới của `P@10`, sau đó đến `P@5`, rồi `P@20`; nếu hòa hoàn toàn sẽ chọn theo thứ tự đăng ký trước.

| Phương pháp trên Development | P@5 | P@10 | P@20 |
| --- | --- | --- | --- |
| V1 class | **0.80** | [0.80, 0.90] | [0.50, 0.55] |
| V2 original | 0.00 | 0.10 | [0.10, 0.20] |
| V3 spatial | [0.60, 0.80] | [0.80, 0.90] | [0.50, 0.60] |
| V4 original, 0.45 / 0.20 / 0.35 | [0.60, 0.80] | [0.70, 0.80] | [0.50, 0.55] |
| Prompt tốt nhất, “A street scene with a person beside a car.” | [0.80, 1.00] | [0.50, 0.70] | [0.35, 0.50] |
| Ensemble 5 prompt | [0.40, 0.60] | [0.30, 0.50] | [0.20, 0.30] |
| Hybrid được chọn, 0.00 / 0.25 / 0.75 | [0.60, 0.80] | [0.80, 0.90] | [0.50, 0.55] |

Giá trị đơn biểu thị Precision chính thức; cặp `[cận dưới, cận trên]` biểu thị khoảng tương thích với các nhãn Uncertain. Nhãn Outside Scope luôn chiếm một vị trí kết quả và đóng góp 0 mẫu đúng. Bốn cấu hình Hybrid đồng hạng trên cả ba ngưỡng, cấu hình đầu tiên được chọn theo giao thức; V1 bằng cận dưới P@10 và vượt qua ở tiêu chí phụ P@5. Kết quả chi tiết lưu trong [prompt_comparison.csv](results/optimization/prompt_comparison.csv) và [hybrid_sweep.csv](results/optimization/hybrid_sweep.csv).

Toàn bộ 20 ảnh BDD100K thuộc Development đều mang nhãn Negative; Wikimedia Commons chứa toàn bộ 13 mẫu Positive xác nhận, 2 Negative, 4 Uncertain và 1 Outside Scope. V2 gốc đạt điểm cosine trung bình cao hơn trên BDD (`0.2472` so với `0.2233`), trong khi YOLO phát hiện đủ cả hai lớp mục tiêu trên 12 ảnh Wikimedia so với 4 ảnh BDD. V2 đưa cả 5 kết quả đầu từ BDD, ngược lại V1, V3 và V4 đưa cả 5 kết quả đầu từ Wikimedia. Việc mã hóa lại toàn bộ 40 ảnh Development tái tạo vector đặc trưng trong sai số `1.79 × 10⁻⁷` mỗi thành phần. [Phân phối xuyên miền](results/optimization/domain_analysis.json) · [Phân tích lỗi Development](results/optimization/error_analysis.md)

**Đề xuất cho Phase 4.3:** Chọn **V1 Class Search** làm phương pháp chính cho truy vấn person/car; câu prompt ngữ nghĩa đề xuất là `"A street scene with a person beside a car."` và trọng số Hybrid tối ưu là `0.00 CLIP / 0.25 Class Confidence / 0.75 Spatial`. Giữ nguyên `seed = 82`, ngưỡng tin cậy YOLO `0.25`, `NMS IoU = 0.45` và các ngưỡng không gian 2D hiện tại. Các bộ kiểm tra dataset, feature và development search đều đạt chuẩn toàn vẹn và bảo toàn SHA-256 của file đánh giá thủ công.

## 9. Đánh giá Development cuối cùng & Kiểm định kiến trúc CLIP

Dựa trên bộ nhãn chính thức (`13 Positive, 22 Negative, 4 Uncertain, 1 Outside Scope`), chạy lại 6 phương pháp finalist tái lập chính xác các khoảng cận Phase 4.2 tại `K = 5, 10, 20`: `V1`, `V3` và `Hybrid 1` cùng đạt 8 ảnh Positive xác nhận trong Top-10, với số lượng trong Top-5 lần lượt là 4, 3 và 3. Do đó **V1** đứng đầu theo thứ tự ưu tiên `10 → 5 → 20` (`P@5 = 0.80`, `P@10 = [0.80, 0.90]`, `P@20 = [0.50, 0.55]`). [So sánh 6 phương pháp](results/optimization/final_model_selection.md)

Trong kiểm định ghép cặp hai hàm kích hoạt CLIP, cả `GELU` và `QuickGELU` sử dụng cùng trọng số checkpoint, token ID và phép tiền xử lý ảnh. Chuyển sang `QuickGELU` làm thay đổi thứ hạng `37/40` vị trí của V2 ban đầu, `34/40` vị trí của Prompt 4 và `29/40` vị trí của V4 ban đầu; `P@10` thay đổi từ `0.10 → 0.00` (V2 ban đầu), `[0.50, 0.70] → [0.60, 0.80]` (Prompt 4) và `[0.70, 0.80] → [0.60, 0.70]` (V4 ban đầu). Do V1 chỉ dùng YOLO11n và các phép đối chứng đã đăng ký trước dùng cache `GELU`, hệ thống giữ `GELU` cho cấu hình khóa và ghi nhận `QuickGELU` như một thực nghiệm độ nhạy kỹ thuật trên Development. [Bằng chứng kỹ thuật](results/optimization/technical_audit.md) · [Bản nháp khóa tham số](results/optimization/parameter_lock_draft.json) · [Cấu hình đề xuất](configs/search_final.yaml)

---

## 10. Phase 4.4 — Khóa tham số & Đánh giá độc lập trên Candidate (`HUMAN_VERIFIED`)

Sau khi xác nhận cấu hình Phase 4.3 (`primary_method: v1`, `CLIP activation: GELU` kèm feature cache bảo toàn, giữ `QuickGELU` làm thực nghiệm phụ trên Development), các tham số được khóa chính thức không tinh chỉnh thêm, chạy xếp hạng trên **160 ảnh Candidate** (`80 BDD100K + 80 Wikimedia Commons`), và xác minh **89 ảnh duy nhất** thuộc **Mode B2 — Pooled Top-20 xuyên miền**:

- **Cấu hình đã khóa & biên nhận khóa:** [configs/search_locked.yaml](configs/search_locked.yaml) (`parameters_locked: true`, `active_split: candidate`, `seed: 82`, `top_k_values: [5, 10, 20]`, YOLO `conf=0.25` / `iou=0.45`) và [results/optimization/parameter_lock.json](results/optimization/parameter_lock.json) (xác minh SHA-256 của `manifest.csv` là `de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b`, bản nháp/metrics Phase 4.3 và cả hai checkpoint mô hình). Các file đề xuất lịch sử [configs/search_final.yaml](configs/search_final.yaml) và [configs/search.yaml](configs/search.yaml) được giữ nguyên.
- **6 phương pháp đối chứng tách biệt:**
  1. `v1` — V1 Class Search (`["person", "car"]`, phương pháp chính đã khóa)
  2. `v2` — V2 CLIP Ban đầu (`"A person next to a car"`, ViT-B-32 GELU)
  3. `v3` — V3 Spatial Search
  4. `v4` — V4 Hybrid Ban đầu (`0.45 / 0.20 / 0.35`, prompt ban đầu)
  5. `prompt_4` — Prompt 4 CLIP Tối ưu (`"A street scene with a person beside a car."`, ViT-B-32 GELU)
  6. `hybrid_1` — Hybrid 1 Class + Spatial (`0.00 / 0.25 / 0.75`)
- **Xác nhận cuối cùng & Truy vết nguồn gốc nhãn:**
  - **Người đánh giá cuối cùng:** **Hoàng Quảng Quyền** (`MSHV: 2A202603082`) — Trạng thái: `HUMAN_VERIFIED`.
  - **Nguồn nhãn chính thức:** `evaluation/private/candidate_review.csv` (`89 REVIEWED` trong Mode B2: **32 Positive, 52 Negative, 5 Uncertain, 0 Outside Scope**; `71` ảnh Candidate ngoài Pooled Top-20 giữ `PENDING_USER_REVIEW`).
  - **Lưu trữ lịch sử kiểm chứng (`evaluation/private/history/`):** Bản chụp trước khi xác nhận (`candidate_review_initial_pending.csv`, `candidate_ai_review_initial.csv`), nhật ký đối chiếu Pass 2 (**27 / 29 = 93.10%** đồng thuận ban đầu; 2 ca bảo thủ chuyển `Uncertain`: `93fcc01f-00000000`, `ab309345-00000000`) và biên bản SHA-256 (`human_confirmation_record.json`) được lưu nguyên vẹn trong thư mục private. [evaluation/development_review.csv](evaluation/development_review.csv) được giữ nguyên vẹn.
  - **Phạm vi & Chính sách chỉ số:** `evaluation_scope = POOLED_TOP_20_CROSS_DOMAIN`; `Recall@K` và `mAP` bị vô hiệu (`PROHIBITED_WITHOUT_FULL_160_GROUND_TRUTH`) do mới đánh giá 89 ảnh gộp Top-20 xuyên suốt Combined, BDD100K và Wikimedia Commons thay vì đủ 160 ảnh. Khi xuất hiện nhãn `Uncertain` trong Top-K, hệ thống báo cáo cặp `[cận dưới, cận trên]`.

### 10.1 Đánh giá Candidate tổng hợp (`Combined`, `n = 160`; `32 Positive / 52 Negative / 5 Uncertain / 0 Outside Scope / 71 Pending`)

| Phương pháp | Precision@5 | Precision@10 | Precision@20 | Phân bố nguồn Top-5 | Phân bố nguồn Top-10 | Phân bố nguồn Top-20 |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **`v1` (Phương pháp chính đã khóa)** | **0.8000** (4/5) | 0.7000 (7/10) | 0.6000 (12/20) | 5 Wikimedia | 9 Wikimedia / 1 BDD | 16 Wikimedia / 4 BDD |
| `v2` (CLIP Ban đầu) | 0.0000 (0/5) | [0.2000, 0.3000] (2+, 1?) | [0.1500, 0.2500] (3+, 2?) | 5 BDD | 9 BDD / 1 Wikimedia | 19 BDD / 1 Wikimedia |
| `v3` (Spatial Search) | 0.6000 (3/5) | 0.4000 (4/10) | [0.6000, 0.6500] (12+, 1?) | 4 Wikimedia / 1 BDD | 8 Wikimedia / 2 BDD | 15 Wikimedia / 5 BDD |
| `v4` (Hybrid Ban đầu) | **0.8000** (4/5) | 0.7000 (7/10) | 0.7000 (14/20) | 5 BDD | 6 BDD / 4 Wikimedia | 12 Wikimedia / 8 BDD |
| `prompt_4` (CLIP Tối ưu) | [0.4000, 0.6000] (2+, 1?) | [0.5000, 0.6000] (5+, 1?) | [0.3500, 0.4000] (7+, 1?) | 4 Wikimedia / 1 BDD | 7 Wikimedia / 3 BDD | 13 Wikimedia / 7 BDD |
| `hybrid_1` (Class+Spatial Tối ưu) | **0.8000** (4/5) | **0.8000** (8/10) | **0.7500** (15/20) | 4 Wikimedia / 1 BDD | 9 Wikimedia / 1 BDD | 15 Wikimedia / 5 BDD |

### 10.2 Đánh giá xuyên miền (`BDD100K n = 80` so với `Wikimedia Commons n = 80`)

| Phương pháp | BDD100K P@5 | BDD100K P@10 | BDD100K P@20 | Wikimedia P@5 | Wikimedia P@10 | Wikimedia P@20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1` (Phương pháp chính đã khóa)** | 0.4000 (2/5) | 0.4000 (4/10) | 0.3500 (7/20) | **0.8000** (4/5) | 0.6000 (6/10) | 0.6500 (13/20) |
| `v2` (CLIP Ban đầu) | 0.0000 (0/5) | [0.2000, 0.3000] (2+, 1?) | [0.1500, 0.2500] (3+, 2?) | 0.2000 (1/5) | 0.2000 (2/10) | [0.3500, 0.4000] (7+, 1?) |
| `v3` (Spatial Search) | **0.8000** (4/5) | **0.9000** (9/10) | **0.4500** (9/20) | 0.4000 (2/5) | 0.5000 (5/10) | [0.5000, 0.5500] (10+, 1?) |
| `v4` (Hybrid Ban đầu) | **0.8000** (4/5) | 0.8000 (8/10) | **0.4500** (9/20) | 0.4000 (2/5) | 0.5000 (5/10) | [0.5500, 0.6000] (11+, 1?) |
| `prompt_4` (CLIP Tối ưu) | [0.6000, 0.8000] (3+, 1?) | [0.3000, 0.5000] (3+, 2?) | [0.1500, 0.3000] (3+, 3?) | 0.4000 (2/5) | 0.4000 (4/10) | 0.3500 (7/20) |
| `hybrid_1` (Class+Spatial Tối ưu) | **0.8000** (4/5) | 0.8000 (8/10) | **0.4500** (9/20) | **0.8000** (4/5) | **0.8000** (8/10) | **0.7000** (14/20) |

- **Nhận xét thực nghiệm xuyên miền:**
  - Trên tập **Combined**, `v1` (phương pháp chính đã khóa) đạt `P@5 = 0.8000`, `P@10 = 0.7000`, `P@20 = 0.6000`, trong khi `hybrid_1` đạt `0.8000 / 0.8000 / 0.7500` và `v4` đạt `0.8000 / 0.7000 / 0.7000` (so sánh chi tiết ở mục 11).
  - Trên **BDD100K**, `v3` Spatial Search (`0.80 / 0.90 / 0.45`) và các phương pháp Hybrid `v4` / `hybrid_1` (`0.80 / 0.80 / 0.45`) vượt trội `v1` (`0.40 / 0.40 / 0.35`), trong khi trên **Wikimedia Commons**, `hybrid_1` (`0.80 / 0.80 / 0.70`) và `v1` (`0.80 / 0.60 / 0.65`) đạt Precision@K cao nhất. Thành phần nguồn trong Top-K được ghi nhận mang tính mô tả mà không suy diễn thiên lệch nguồn chỉ từ tỷ lệ truy hồi.
  - Toàn bộ chỉ số chính thức lưu trong [results/candidate/candidate_metrics.json](results/candidate/candidate_metrics.json).

---

## 11. Phase 5 · Ablation Study & Phân tích lỗi

Tệp nhãn Candidate chính thức và hai bản chụp lịch sử khớp hoàn toàn với biên nhận xác nhận (`89` quyết định có hỗ trợ của AI đã được xác nhận theo lô bởi người đánh giá; `71` ảnh còn lại giữ trạng thái `Pending`). Tổng hợp các danh sách lọc theo nguồn và Combined bao phủ đủ toàn bộ ảnh cần thiết để đánh giá cả 6 phương pháp tại `K = 5, 10, 20`. [Mã kiểm tra đầu vào & phạm vi đánh giá](results/ablation/ablation_report.md)

| Kết quả Combined Candidate | P@5 | P@10 | P@20 |
| --- | ---: | ---: | ---: |
| V1 Class Search (phương pháp chính đã khóa) | 4/5 | 7/10 | 12/20 |
| Hybrid 1 (cao nhất quan sát trên Candidate) | 4/5 | 8/10 | 15/20 |
| Thay đổi tuyệt đối | 0 pp | +10 pp | +15 pp |
| Thay đổi tương đối | 0% | +14.29% | +25% |

V4 ban đầu truy hồi được 14 ảnh Positive xác nhận trong 20 vị trí đầu tiên; Hybrid 1 tăng thêm 1 ảnh khi thay đổi đồng thời trọng số CLIP, độ tin cậy lớp và không gian. Prompt 4 cải thiện Combined P@10 thêm 20–40 điểm phần trăm so với V2 ban đầu sau khi xét các nhãn chưa ngã ngũ. Thực nghiệm hàm kích hoạt trên Development cho thấy thay đổi P@10 là `−10 pp` với V2 ban đầu, `+10 pp` với Prompt 4 và `−10 pp` với V4 ban đầu. [Bảng đối chứng đầy đủ](results/ablation/ablation_summary.csv)

Trong Top-20 của V1 có 8 ảnh Negative xác nhận, và cả 8 ảnh đều có sự xuất hiện của cả người và ô tô theo đánh giá trực quan. V2 ban đầu xếp ảnh cảnh đường ướt từ camera hành trình BDD100K không có người rõ ràng ở hạng 1. V3 xếp một ảnh ngã tư Wikimedia ở hạng 1 dù mang nhãn Negative, và một ảnh ngã tư khác ở hạng 18 mang nhãn Uncertain tạo nên khoảng biến thiên `[0.60, 0.65]` của `V3 P@20`. [8 ca phân tích lỗi tiêu biểu](results/ablation/error_analysis.md)

Tại `P@10` Candidate, V3 đạt `0.90` trên BDD100K và `0.50` trên Wikimedia, trong khi V1 đạt `0.40` và `0.60`. Toàn bộ 20 ảnh BDD Development mang nhãn Negative; quá trình gộp Top-20 Candidate thu được 9 ảnh Positive trong 44 ảnh BDD được đánh giá và 23 ảnh Positive trong 45 ảnh Wikimedia được đánh giá. Do tập đánh giá phụ thuộc vào các kết quả được truy hồi, các tỷ lệ này không dùng để ước lượng phân bố toàn kho 160 ảnh. [Biểu đồ so sánh xuyên miền](results/ablation/charts/03_cross_domain.png)

Tất cả các bộ kiểm tra tính toàn vẹn đều xác nhận tính tất định của các bảng xếp hạng Development/Candidate cũng như sự tách biệt tuyệt đối giữa các tập.

---

## 12. Phase 6 · Ứng dụng DriveSearch Web Demo

Ứng dụng **DriveSearch Web Demo** cung cấp giao diện trình diễn và khám phá kết quả thực nghiệm ở chế độ chỉ đọc dựa trên FastAPI ([`backend/app.py`](backend/app.py), [`backend/store.py`](backend/store.py)) và React 19 + TypeScript + Vite ([`frontend/src/`](frontend/src/)):

- **Toàn vẹn dữ liệu & Bảo mật nhãn riêng tư:** Khi khởi động, `ResearchStore` kiểm tra SHA-256 của `configs/search_locked.yaml`, `parameter_lock.json`, `manifest.csv` và toàn bộ 6 file `ranking_*.csv`; không có nhãn đánh giá cá nhân nào bị lộ qua API.
- **Các phân hệ chính:**
  - **Search Explorer (`#search`):** Mặc định phương pháp chính đã khóa `V1 Class Search`, cho phép chuyển đổi giữa 6 phương pháp, hỗ trợ câu truy vấn Anh/Việt (`"A person next to a car"` / `"Người ở cạnh ô tô"`), lọc nguồn (`Combined`, `BDD100K`, `Wikimedia Commons`), chọn `Top 5 / 10 / 20`, chuyển dạng Lưới/Danh sách, và bấm mở **Cửa sổ chi tiết ảnh kèm Bounding Box YOLO11n** (`1,735` phát hiện trong cache).
  - **Algorithm Comparison (`#compare`):** So sánh trực quan hai bảng xếp hạng song song kèm chênh lệch `Precision@K` được tính nhất quán từ [precision_change.py](src/precision_change.py).
  - **Research Dashboard (`#research`):** Hiển thị trực tiếp số liệu thực của `200` ảnh (`40` Dev, `160` Cand), `89` đã đánh giá, `71` Pending, `200/200` xác minh nguồn gốc, `1,735` YOLO detections, `6` phương pháp và đủ `7` biểu đồ Ablation Study (Phase 5), phân tách rõ `V1 Class Search` (**Locked Primary Method**) và `Hybrid 1` (**Best Observed Candidate Performance · Combined**).
  - **Dataset Explorer (`#dataset`):** Duyệt phân trang toàn bộ 200 ảnh (`12` ảnh/trang) theo nguồn và tập dữ liệu.
  - **Trải nghiệm & Khả năng tiếp cận:** Hỗ trợ song ngữ Anh / Việt, giao diện Sáng / Tối (`Dark / Light`), điều hướng đáp ứng trên di động và script khởi chạy thống nhất [scripts/run_demo.sh](scripts/run_demo.sh) được hướng dẫn chi tiết trong [DEMO_GUIDE.md](DEMO_GUIDE.md).

---

## 13. Tổng kết kiểm tra & Mã kiểm tra toàn vẹn (Checksums)

- **Các bộ kiểm tra (`Validators`):** `validate_dataset`, `validate_features`, `validate_search`, `validate_candidate --config configs/search_locked.yaml` và `validate_submission` đều đạt `passed: true` với `errors: []`.
- **Biên dịch Frontend:** `npm --prefix frontend run build` (`tsc --noEmit && vite build`) thành công với 0 lỗi.
- **Kiểm thử tự động:** `pytest -v` vượt qua toàn bộ bộ kiểm thử bao phủ kiểm soát dữ liệu, xác minh nguồn gốc, chuẩn đặc trưng, thuật toán tìm kiếm, ràng buộc tối ưu, khóa tham số Phase 4.4, tính toán Ablation Phase 5, hợp đồng API Web Demo Phase 6 và kiểm tra hồ sơ nộp bài Đề B.
- **Các mã SHA-256 trọng yếu được bảo toàn:**
  - `data/metadata/manifest.csv`: `de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b`
  - `configs/search_locked.yaml`: `c45c298293f83ff77b07473746a53c6aa96b14c0a688b24d4a13d4c3c81d70a5`
  - `results/optimization/parameter_lock.json`: `d9eb8290088960a75a19d228cc89665002f5d31379bff7ddc095cb111b58d7e0`
  - `evaluation/private/candidate_review.csv`: `2d2e7c5d0e357d9f135b26f71be986c00257d52e0af9ad70813ab789cb1813ff`

---

## 14. Khai báo nhóm thực hiện & Công cụ hỗ trợ (Lab Compliance)

- **Nhóm `03082` (Lớp K5-L23):** **Hoàng Quảng Quyền** (`2A202603082`), **Hồ Đăng Mạnh** (`2A202603092`), **Phạm Gia Bách** (`2A202603085`) — phân công chi tiết ghi tại [mục 6.2 của báo cáo nhóm Đề B](B/README.md#62-phân-công-thành-viên).
- **Khai báo công cụ AI & mô hình hỗ trợ:** OpenAI **CLIP ViT-B/32** (`open_clip`) và Ultralytics **YOLO11n** là hai mô hình nền tảng trích xuất đặc trưng và Bounding Box ngoại tuyến. Các công cụ AI lập trình và phân tích đa phương thức đã hỗ trợ viết mã phụ trợ, bộ kiểm thử tự động, chuẩn hóa tài liệu và tạo bộ sàng lọc sơ bộ cho 89 ảnh Mode B2 (`candidate_ai_review.csv`). Toàn bộ 40 nhãn Development được đánh giá mù trực tiếp qua Gradio, và toàn bộ 89 nhãn Candidate Mode B2 được kiểm tra, đối chiếu và xác nhận cuối cùng (`HUMAN_VERIFIED`) bởi **Hoàng Quảng Quyền** với đầy đủ lịch sử lưu truy vết trong `evaluation/private/history/`.
