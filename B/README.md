# BÁO CÁO DAY 16 – ĐỀ B

# DRIVESEARCH – TÌM TÌNH HUỐNG HIẾM TỪ MÔ TẢ BẰNG NGÔN NGỮ TỰ NHIÊN

**Chương trình:** AI20K L2-L3

**Lớp:** K5-L23

**Mã nhóm:** 03082

**Tên dự án:** DriveSearch – Semantic Traffic Scenario Retrieval using CLIP, YOLO and Spatial Reasoning.

**Tình huống nghiên cứu:** A person next to a car – Người ở cạnh ô tô.

**Repository:** https://github.com/quyenhoang0712/K5-L23-Day16-DriveSearch

---

## 1. Vấn đề và nghiên cứu

### 1.1. Đặt vấn đề

Trong quá trình phát triển các hệ thống trí tuệ nhân tạo phục vụ giao thông thông minh và xe tự hành, việc tìm kiếm những tình huống cụ thể trong kho dữ liệu hình ảnh có vai trò quan trọng đối với quá trình xây dựng, huấn luyện và đánh giá mô hình.

Các phương pháp tìm kiếm truyền thống dựa trên từ khóa hoặc nhãn đối tượng chỉ xác định được sự xuất hiện của các đối tượng trong ảnh mà chưa thể hiện đầy đủ mối quan hệ giữa chúng.

Ví dụ, hình ảnh có cả người và ô tô không đồng nghĩa với việc người đó đang ở cạnh ô tô.

Vì vậy, nhóm xây dựng dự án DriveSearch nhằm nghiên cứu khả năng kết hợp tìm kiếm ngữ nghĩa, nhận diện đối tượng và suy luận không gian để truy xuất những hình ảnh phù hợp với mô tả tình huống giao thông.

### 1.2. Mục tiêu nghiên cứu

- Xây dựng kho dữ liệu hình ảnh giao thông có nguồn gốc và quyền sử dụng rõ ràng.
- Chuyển mô tả ngôn ngữ tự nhiên thành các tiêu chí xác minh trực quan.
- Ứng dụng CLIP để tìm kiếm hình ảnh theo ngữ nghĩa.
- Ứng dụng YOLO11n để phát hiện các đối tượng.
- Xây dựng phương pháp đánh giá mối quan hệ không gian giữa người và ô tô.
- So sánh các phương pháp bằng chỉ số Precision@K.
- Phân tích lỗi và đánh giá khả năng cải thiện của từng phương pháp.
- Xây dựng ứng dụng web để trình diễn kết quả nghiên cứu.

### 1.3. Giả thuyết nghiên cứu

Phương pháp kết hợp thông tin nhận diện đối tượng và mối quan hệ không gian giữa các đối tượng có thể cải thiện độ chính xác tìm kiếm so với phương pháp chỉ dựa trên sự xuất hiện của lớp đối tượng.

### 1.4. Cơ sở lý thuyết và công nghệ

**CLIP – Contrastive Language–Image Pre-training**

CLIP cho phép biểu diễn hình ảnh và văn bản trong cùng một không gian đặc trưng. Độ tương đồng giữa vector hình ảnh và vector văn bản được sử dụng để xếp hạng mức độ phù hợp của ảnh với câu truy vấn.

**YOLO11n – You Only Look Once**

YOLO11n được sử dụng để phát hiện người, ô tô và các phương tiện giao thông, cung cấp thông tin về lớp đối tượng, bounding box và độ tin cậy.

**Spatial Reasoning – Suy luận không gian**

Phương pháp sử dụng vị trí tương đối giữa các bounding box để đánh giá sự gần nhau và quan hệ liền kề giữa người và ô tô trong hình ảnh.

**Hybrid Search – Tìm kiếm kết hợp**

Kết hợp điểm tương đồng ngữ nghĩa, độ tin cậy nhận diện đối tượng và điểm quan hệ không gian để xây dựng các phương pháp xếp hạng hình ảnh.

Tài liệu kỹ thuật sử dụng trong quá trình tổng hợp nghiên cứu:

- `evaluation/relevance_guideline.md`
- `configs/search_locked.yaml`
- `results/optimization/technical_audit.md`
- `results/ablation/ablation_report.md`

Tài liệu tham khảo học thuật bổ sung: Radford và cộng sự (2021), Learning Transferable Visual Models From Natural Language Supervision.

https://proceedings.mlr.press/v139/radford21a.html

### 1.5. Tiêu chí xác minh tình huống

Câu truy vấn chính:

- Tiếng Anh: `A person next to a car`
- Tiếng Việt: `Người ở cạnh ô tô`

| Nhãn | Tiêu chí |
|---|---|
| Positive | Có người và ô tô thật xuất hiện liền kề nhau trong ảnh, không có vật cản lớn ngăn cách |
| Negative | Thiếu người hoặc ô tô, hai đối tượng ở xa nhau hoặc không đáp ứng quan hệ liền kề |
| Uncertain | Không đủ thông tin để xác định do che khuất, ảnh mờ hoặc bị cắt |
| Outside Scope | Hình ảnh nằm ngoài phạm vi tình huống giao thông |
| Pending | Hình ảnh chưa được xác minh |

Việc đánh giá dựa trên quan sát trực tiếp ảnh 2D, không dựa vào điểm số của thuật toán.

Nhóm không suy diễn khoảng cách vật lý 3D, trạng thái chuyển động hoặc trạng thái đỗ xe từ một hình ảnh tĩnh.

---

## 2. Dữ liệu và quyền sử dụng

### 2.1. Quá trình xây dựng dữ liệu

Trong giai đoạn đầu, dự án sử dụng bộ dữ liệu COCO để xây dựng và kiểm tra quy trình xử lý.

Sau quá trình đánh giá, nhóm nhận thấy cần sử dụng dữ liệu có bối cảnh giao thông phù hợp hơn với tình huống nghiên cứu.

Nhóm chuyển sang sử dụng hai nguồn dữ liệu chính là BDD100K và Wikimedia Commons. Dữ liệu COCO ban đầu được sao lưu để bảo toàn kết quả thực nghiệm trước đó.

### 2.2. Nguồn dữ liệu

| Nguồn dữ liệu | Thu thập ban đầu | Sử dụng | Loại bỏ |
|---|---:|---:|---:|
| BDD100K | 100 | 100 | 0 |
| Wikimedia Commons | 128 | 100 | 28 |
| Tổng cộng | 228 | 200 | 28 |

BDD100K cung cấp hình ảnh giao thông từ camera hành trình. Wikimedia Commons bổ sung sự đa dạng về góc nhìn, người đi bộ, phương tiện và bối cảnh giao thông.

Nguồn dữ liệu chính thức:

- https://github.com/bdd100k/bdd100k
- https://commons.wikimedia.org/

### 2.3. Kiểm soát chất lượng dữ liệu

Nhóm thực hiện các bước kiểm tra sau:

- Kiểm tra khả năng đọc và giải mã hình ảnh.
- Kiểm tra sự phù hợp với phạm vi nghiên cứu.
- Phát hiện hình ảnh trùng lặp bằng SHA-256.
- Kiểm tra ảnh gần trùng lặp bằng perceptual hash.
- Kiểm tra sự trùng lặp nhóm video hoặc chuỗi ảnh giữa các tập.
- Xác minh nguồn gốc và giấy phép.

Kết quả:

| Tiêu chí kiểm tra | Kết quả |
|---|---:|
| Tổng số ảnh trong kho chính | 200 |
| Tệp ảnh bị lỗi | 0 |
| Ảnh trùng lặp chính xác | 0 |
| Ảnh gần trùng lặp theo ngưỡng pHash | 0 |
| Nhóm video hoặc chuỗi ảnh trùng giữa hai tập | 0 |
| Ảnh được xác minh nguồn gốc | 200/200 |
| Ảnh loại do chất lượng hoặc phạm vi | 26 |
| Ảnh dư so với mục tiêu | 2 |

### 2.4. Phân chia dữ liệu

Nhóm sử dụng seed = 82 để hỗ trợ khả năng tái lập thực nghiệm.

| Nguồn | Development | Candidate | Tổng |
|---|---:|---:|---:|
| BDD100K | 20 | 80 | 100 |
| Wikimedia Commons | 20 | 80 | 100 |
| Tổng cộng | 40 | 160 | 200 |

Tập Development được sử dụng để đánh giá ban đầu, tối ưu câu truy vấn, trọng số và lựa chọn phương pháp.

Tập Candidate được sử dụng để đánh giá sau khi cấu hình thực nghiệm đã được khóa.

Những hình ảnh liên quan thuộc cùng nhóm video hoặc chuỗi ảnh được giữ trong cùng một tập nhằm hạn chế rò rỉ dữ liệu.

Đơn vị đánh giá của bài toán là hình ảnh tĩnh (image).

Theo metadata `video_or_series_group` và hai bảng xếp hạng Top-20, V1 và Hybrid 1 đều có 19 nhóm cảnh riêng biệt trong danh sách của mình. Hai danh sách có 9 ảnh trùng nhau; hợp hai danh sách gồm 31 ảnh duy nhất thuộc 28 nhóm cảnh.

### 2.5. Quyền sử dụng dữ liệu

**BDD100K Images 10K**

Sử dụng cho mục đích học tập và nghiên cứu theo điều khoản BDD100K License. Việc sử dụng thương mại phải tuân thủ các yêu cầu cấp phép tương ứng.

**Wikimedia Commons**

Kiểm tra giấy phép riêng của từng hình ảnh, bao gồm CC BY, CC BY-SA, CC0 và Public Domain.

Nhóm lưu thông tin nguồn, tác giả, giấy phép, mã ảnh và dữ liệu xác minh trong các tệp:

- `data/metadata/manifest.csv`
- `data/metadata/sources.csv`
- `data/metadata/licenses.csv`
- `data/metadata/provenance.csv`
- `data/metadata/split_manifest.csv`
- `data/metadata/duplicate_report.csv`

Ảnh gốc và dữ liệu đánh giá riêng tư được quản lý cục bộ. Việc chia sẻ ảnh, nhãn và trọng số mô hình ra ngoài phạm vi bài lab cần tuân thủ điều khoản tương ứng.

---

## 3. Cài đặt và chạy lại

### 3.1. Môi trường thực nghiệm

| Thành phần | Công nghệ |
|---|---|
| Ngôn ngữ lập trình | Python 3.12.16 |
| Hệ điều hành thực nghiệm | macOS ARM64 |
| Phần cứng | Apple M1, RAM 8 GB |
| Thiết bị xử lý | Apple MPS / CPU fallback |
| Deep Learning | PyTorch |
| Image Embedding | CLIP ViT-B/32 |
| Object Detection | YOLO11n |
| Công cụ xác minh | Gradio |
| Backend | FastAPI |
| Frontend | React 19.2.6 |
| Ngôn ngữ Frontend | TypeScript 5.9.3 |
| Công cụ build | Vite 7.3.6 |
| Quản lý mã nguồn | GitHub |

### 3.2. Quy trình triển khai dự án

Dự án được triển khai qua 6 Phase. Các tiêu đề dưới đây mô tả chức năng chính của từng giai đoạn.

#### Phase 1 – Dataset Preparation

Mục tiêu của Phase 1 là xây dựng kho dữ liệu phục vụ bài toán tìm kiếm.

Công việc thực hiện:

- Thu thập dữ liệu hình ảnh.
- Xây dựng cấu trúc lưu trữ.
- Tạo metadata và mã định danh.
- Kiểm tra chất lượng dữ liệu.
- Xây dựng quy trình chia tập.

Bộ dữ liệu COCO ban đầu được sử dụng để xây dựng quy trình thử nghiệm, sau đó được sao lưu khi chuyển sang kho dữ liệu giao thông phù hợp hơn.

#### Phase 2 – Feature Extraction

Sử dụng CLIP ViT-B/32 để trích xuất vector đặc trưng hình ảnh và YOLO11n để nhận diện các đối tượng giao thông.

Sau khi cập nhật kho dữ liệu, nhóm chạy lại quá trình trích xuất đặc trưng trên 200 ảnh chính thức.

Kết quả CLIP:

- Số ảnh được xử lý: 200.
- Kích thước vector: 512 chiều.
- Kích thước ma trận: 200 × 512.
- Kiểu dữ liệu: float32.
- Vector được chuẩn hóa L2.
- Không có giá trị NaN hoặc Inf.

Kết quả YOLO11n:

| Đối tượng | Số lượt phát hiện |
|---|---:|
| Person | 804 |
| Car | 788 |
| Truck | 62 |
| Bus | 47 |
| Motorcycle | 17 |
| Bicycle | 17 |
| Tổng cộng | 1.735 |

Các số liệu trên là kết quả dự đoán của mô hình, không phải nhãn ground truth.

Sản phẩm của quá trình trích xuất:

- `features/image_embeddings.npy`
- `features/image_index.csv`
- `features/detections.json`

#### Phase 3 – Search Engine and Dataset Improvement

Xây dựng bốn phương pháp tìm kiếm ban đầu.

| Phiên bản | Phương pháp | Mô tả |
|---|---|---|
| V1 | Class Search | Tìm kiếm theo lớp đối tượng |
| V2 | CLIP Semantic Search | Tìm kiếm theo độ tương đồng ảnh và văn bản |
| V3 | Spatial Search | Tìm kiếm theo quan hệ không gian |
| V4 | Hybrid Search | Kết hợp CLIP, Class Confidence và Spatial Score |

Trong Phase 3.2, nhóm cải thiện kho dữ liệu bằng cách thay thế dữ liệu COCO với 100 ảnh BDD100K và 100 ảnh Wikimedia Commons.

Nhóm kiểm tra lại chất lượng, quyền sử dụng, nhóm cảnh và chia tập trước khi trích xuất đặc trưng và chạy lại Search Engine.

Các tệp mã nguồn liên quan:

- `src/class_search.py`
- `src/semantic_search.py`
- `src/spatial_search.py`
- `src/hybrid_search.py`
- `src/search_engine.py`

#### Phase 4 – Evaluation and Optimization

Phase 4 gồm bốn giai đoạn nhỏ.

**Phase 4.1 – Human Evaluation**

Xây dựng công cụ Gradio để xác minh hình ảnh mà không hiển thị điểm số hoặc thứ hạng của các thuật toán.

Toàn bộ 40 ảnh Development được đánh giá.

| Nhãn | Số lượng |
|---|---:|
| Positive | 13 |
| Negative | 22 |
| Uncertain | 4 |
| Outside Scope | 1 |
| Pending | 0 |
| Tổng cộng | 40 |

**Phase 4.2 – Optimization**

Thực hiện thử nghiệm năm câu truy vấn tiếng Anh, một phương pháp kết hợp các prompt và sáu cấu hình trọng số Hybrid trên tập Development.

Câu truy vấn CLIP tối ưu được lựa chọn:

`A street scene with a person beside a car.`

Cấu hình Hybrid 1:

- CLIP Similarity: 0.00.
- Class Confidence: 0.25.
- Spatial Score: 0.75.

**Phase 4.3 – Final Development Evaluation**

Đánh giá lại sáu phương pháp, so sánh Precision@5, Precision@10 và Precision@20.

V1, V3 và Hybrid 1 cùng đạt cận dưới Precision@10 là 80%.

V1 được lựa chọn làm phương pháp chính do có kết quả Precision@5 cao hơn theo quy tắc lựa chọn đã xác định.

Nhóm đồng thời thực hiện kiểm tra ảnh hưởng của GELU và QuickGELU đối với CLIP. Cấu hình GELU được giữ lại để đảm bảo tính nhất quán với thực nghiệm đã đăng ký.

**Phase 4.4 – Parameter Lock and Candidate Evaluation**

Khóa cấu hình thực nghiệm trước khi đánh giá Candidate.

- Primary Method: V1.
- Seed: 82.
- Candidate pool: 160 ảnh.
- K: 5, 10 và 20.
- YOLO Confidence Threshold: 0.25.
- NMS IoU: 0.45.
- Phương thức đánh giá: Pooled Top-20 Cross-Domain.

Trong 160 ảnh Candidate, có 89 ảnh thuộc kho kết quả gộp được đánh giá với sự hỗ trợ của AI và được người đánh giá xác nhận.

Còn 71 ảnh chưa được xác minh.

Cấu hình chính thức được lưu tại:

`configs/search_locked.yaml`

#### Phase 5 – Ablation Study and Error Analysis

Mục tiêu của Phase 5 là phân tích sự đóng góp của các thành phần tìm kiếm, so sánh hiệu quả giữa các phương pháp và xác định nguyên nhân của kết quả sai.

Sáu phương pháp được đưa vào thực nghiệm:

- V1 Class Search.
- V2 CLIP Original.
- V3 Spatial Search.
- V4 Hybrid Original.
- Prompt 4 – Optimized CLIP.
- Hybrid 1 – Class and Spatial.

Kết quả cho thấy Hybrid 1 đạt Precision@20 cao nhất trên kho Candidate tổng hợp với 15/20 ảnh đúng, tương ứng 75%.

Nhóm thực hiện thêm phân tích theo từng nguồn dữ liệu, so sánh Development với Candidate và phân tích các trường hợp tìm kiếm sai.

Theo báo cáo kiểm thử Phase 5, cả bốn bộ kiểm tra tính toàn vẹn đều đạt yêu cầu và 52 bài kiểm thử thành công.

Sản phẩm:

- `results/ablation/ablation_report.md`
- `results/ablation/error_analysis.md`
- Các bảng so sánh và biểu đồ thực nghiệm trong `results/ablation/`.

#### Phase 6 – Web Demo and System Integration

Phase 6 xây dựng ứng dụng web nhằm tích hợp các kết quả nghiên cứu của năm Phase trước thành hệ thống trình diễn trực quan.

Kiến trúc hệ thống gồm ba thành phần:

1. Frontend: React, TypeScript và Vite.
2. Backend: Python và FastAPI.
3. Data Layer: Dataset, metadata, kết quả xếp hạng và chỉ số đánh giá đã lưu.

Các chức năng được triển khai ở lớp API:

| Chức năng | Nội dung |
|---|---|
| Search | Tìm kiếm theo truy vấn đã khóa |
| Compare | So sánh hai phương pháp tìm kiếm |
| Research | Hiển thị kết quả nghiên cứu |
| Dataset | Duyệt và lọc bộ dữ liệu |
| Image Detail | Truy xuất thông tin chi tiết hình ảnh |
| Charts | Hiển thị biểu đồ thực nghiệm |

Các API chính:

| Endpoint | Chức năng |
|---|---|
| `/api/health` | Kiểm tra trạng thái Backend |
| `/api/info` | Lấy thông tin cấu hình |
| `/api/search` | Truy xuất kết quả tìm kiếm |
| `/api/compare` | So sánh phương pháp |
| `/api/research` | Lấy kết quả nghiên cứu |
| `/api/dataset` | Duyệt dữ liệu |
| `/api/images/{iid}` | Lấy thông tin ảnh |
| `/api/media/{iid}` | Truy xuất hình ảnh |
| `/api/charts/{chart_id}` | Truy xuất biểu đồ |

Hệ thống hỗ trợ lựa chọn sáu phương pháp, ba phạm vi nguồn dữ liệu và ba giá trị Top-K.

Ứng dụng sử dụng kết quả thực nghiệm đã lưu thay vì tự ý thay đổi cấu hình hoặc chạy lại quá trình tối ưu.

Phạm vi truy vấn của phiên bản demo hiện tại giới hạn ở tình huống tiếng Anh và tiếng Việt đã được xác định. Đây chưa phải công cụ tìm kiếm tự do với mọi mô tả giao thông.

### 3.3. Hướng dẫn cài đặt và chạy lại

**Bước 1: Clone repository**

```bash
git clone https://github.com/quyenhoang0712/K5-L23-Day16-DriveSearch.git
cd K5-L23-Day16-DriveSearch
```

**Bước 2: Tạo môi trường Python**

```bash
python -m venv .venv
```

Kích hoạt trên Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Kích hoạt trên Linux hoặc macOS:

```bash
source .venv/bin/activate
```

**Bước 3: Cài đặt thư viện**

```bash
pip install -r requirements.txt
```

**Bước 4: Kiểm tra dữ liệu và đặc trưng**

```bash
python -m src.validate_dataset
python -m src.validate_features
python -m src.validate_search
```

**Bước 5: Kiểm tra kết quả Candidate**

```bash
python -m src.validate_candidate --config configs/search_locked.yaml
```

**Bước 6: Tái tạo kết quả Ablation Study**

```bash
python -m src.ablation_study
```

**Bước 7: Kiểm thử**

```bash
python -m pytest -v
```

**Bước 8: Build Frontend**

```bash
cd frontend
npm install
npm run build
cd ..
```

Có thể khởi chạy ứng dụng FastAPI bằng Uvicorn nếu môi trường đã cài đầy đủ các thư viện Backend:

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Truy cập địa chỉ:

`http://127.0.0.1:8000`

Các lệnh chạy web cần được kiểm tra lại trên môi trường triển khai thực tế của nhóm.

Việc tái lập đầy đủ thực nghiệm yêu cầu có dataset, model cache và các tệp đánh giá cục bộ không được đưa lên GitHub công khai.

---

## 4. Đối chứng và kết quả

### 4.1. Phương pháp đối chứng – V1 Class Search

V1 sử dụng thông tin nhận diện đối tượng từ YOLO11n, ưu tiên những ảnh chứa đồng thời người và ô tô.

Ưu điểm của phương pháp là đơn giản, dễ triển khai và không yêu cầu tính toán độ tương đồng giữa hình ảnh và văn bản.

Hạn chế là chưa đánh giá trực tiếp được mối quan hệ không gian giữa hai đối tượng.

### 4.2. Phương pháp cải tiến – Hybrid 1

Hybrid 1 kết hợp điểm tin cậy nhận diện đối tượng với điểm quan hệ không gian.

Công thức:

**Score = 0.25 × Class Confidence + 0.75 × Spatial Score**

Phương pháp ưu tiên các hình ảnh có cặp người và ô tô xuất hiện gần nhau theo vị trí bounding box.

Hybrid 1 được sử dụng làm phương pháp Proposed trong phép so sánh của báo cáo này. V1 vẫn là phương pháp chính đã khóa theo giao thức thực nghiệm.

### 4.3. Điều kiện so sánh

- Cùng một kho Candidate gồm 160 ảnh.
- Cùng câu truy vấn tình huống.
- Cùng tiêu chí xác minh trực quan.
- Cùng đơn vị đánh giá là image.
- Cùng giá trị K.
- Không thay đổi tham số dựa trên kết quả Candidate.

Công thức đánh giá:

**Precision@K = Số ảnh đúng trong K kết quả đầu / K**

Nếu có ảnh Uncertain trong Top-K, báo cáo khoảng giá trị từ số ảnh chắc chắn đúng chia K đến số ảnh chắc chắn đúng cộng ảnh Uncertain chia K.

### 4.4. Kết quả xác minh Candidate

| Nhãn | Số lượng |
|---|---:|
| Positive | 32 |
| Negative | 52 |
| Uncertain | 5 |
| Outside Scope | 0 |
| Pending | 71 |
| Tổng cộng | 160 |

Số ảnh đã được đánh giá: 89/160, tương ứng 55,625%.

Số ảnh chưa được đánh giá: 71/160, tương ứng 44,375%.

### 4.5. Kết quả so sánh sáu phương pháp

| Phương pháp | P@5 | P@10 | P@20 |
|---|---:|---:|---:|
| V1 Class Search | 80% | 70% | 60% |
| V2 CLIP Original | 0% | 20–30% | 15–25% |
| V3 Spatial Search | 60% | 40% | 60–65% |
| V4 Hybrid Original | 80% | 70% | 70% |
| Prompt 4 | 40–60% | 50–60% | 35–40% |
| Hybrid 1 | 80% | 80% | 75% |

Hybrid 1 đạt kết quả quan sát cao nhất trên kho Candidate tổng hợp theo quy tắc xếp hạng đã đăng ký.

V1 duy trì kết quả tốt dù chỉ sử dụng thông tin lớp đối tượng.

CLIP Original đạt kết quả thấp hơn do mô hình chưa phân biệt tốt yêu cầu về mối quan hệ cụ thể giữa người và ô tô.

### 4.6. So sánh Baseline và Proposed

| Chỉ số | Baseline – V1 | Proposed – Hybrid 1 |
|---|---:|---:|
| Số ảnh đúng Top-5 | 4/5 | 4/5 |
| Precision@5 | 80% | 80% |
| Số ảnh đúng Top-10 | 7/10 | 8/10 |
| Precision@10 | 70% | 80% |
| Số ảnh đúng Top-20 | 12/20 | 15/20 |
| Precision@20 | 60% | 75% |
| Số ảnh sai Top-20 | 8 | 5 |
| Uncertain Top-20 | 0 | 0 |

Mức cải thiện tuyệt đối tại Top-20:

75% − 60% = 15 điểm phần trăm.

Mức cải thiện tương đối:

(75% − 60%) / 60% × 100% = 25%.

Hybrid 1 truy xuất thêm 3 ảnh đúng trong 20 kết quả đầu tiên so với V1.

### 4.7. Kết quả theo nguồn dữ liệu

| Phương pháp | BDD100K P@10 | Wikimedia P@10 |
|---|---:|---:|
| V1 | 4/10 – 40% | 6/10 – 60% |
| V2 | 2–3/10 – 20–30% | 2/10 – 20% |
| V3 | 9/10 – 90% | 5/10 – 50% |
| V4 | 8/10 – 80% | 5/10 – 50% |
| Prompt 4 | 3–5/10 – 30–50% | 4/10 – 40% |
| Hybrid 1 | 8/10 – 80% | 8/10 – 80% |

Kết quả cho thấy hiệu quả của từng phương pháp có sự khác biệt theo nguồn dữ liệu.

Hybrid 1 đạt Precision@10 bằng nhau trên hai nguồn trong thực nghiệm này. Tuy nhiên, chưa đủ cơ sở để khẳng định phương pháp không có thiên lệch theo nguồn dữ liệu.

### 4.8. Nhận xét kết quả

Việc kết hợp thông tin lớp đối tượng và quan hệ không gian giúp cải thiện kết quả tìm kiếm trên kho dữ liệu của nhóm.

Tuy nhiên, Hybrid 1 và V1 không chỉ khác nhau ở thành phần Spatial Score mà còn khác cách tính điểm tin cậy. Do đó, kết quả cải thiện không thể được quy hoàn toàn cho riêng thành phần không gian.

Nhóm chưa tính Recall@K và mAP vì chưa có ground truth đầy đủ cho toàn bộ 160 ảnh Candidate.

Các kết quả hiện tại mang tính thực nghiệm mô tả, chưa chứng minh ý nghĩa thống kê hoặc khả năng tổng quát hóa trên mọi bộ dữ liệu.

### 4.9. Minh chứng thực nghiệm

- [evidence/selected.csv](evidence/selected.csv) (40 dòng Top-20: `baseline` V1 và `proposed` Hybrid 1)
- [data_manifest.csv](data_manifest.csv) (200 mẫu: 40 `dev` và 160 `pool`)
- [submission.json](submission.json)
- `results/candidate/candidate_metrics.json`
- `results/candidate/ranking_v1.csv`
- `results/candidate/ranking_hybrid_1.csv`
- `results/ablation/ablation_report.md`
- `results/ablation/error_analysis.md`
- `configs/search_locked.yaml`

Bảng [evidence/selected.csv](evidence/selected.csv) của bài nộp chứa đầy đủ 20 kết quả V1 (`12/20 = 60%`) và 20 kết quả Hybrid 1 (`15/20 = 75%`), đối chiếu trực tiếp với nhãn xác minh chính thức của nhóm.

---

## 5. Phân tích lỗi và bước tiếp theo

### 5.1. Lỗi của phương pháp V1

Trong Top-20, V1 có 8 kết quả sai.

Cả 8 ảnh đều chứa người và ô tô nhưng không thỏa mãn điều kiện liền kề.

Nguyên nhân là phương pháp chỉ dựa vào lớp đối tượng và độ tin cậy, chưa kiểm tra đầy đủ mối quan hệ không gian.

### 5.2. Lỗi của phương pháp CLIP

**Image ID:** `a463a36f-d81ea37e`

**Phương pháp:** V2 CLIP Original.

**Thứ hạng:** 1.

**Nhãn:** Negative.

Ảnh thể hiện cảnh đường giao thông ướt với nhiều ô tô nhưng không có người xuất hiện rõ ràng.

CLIP vẫn xếp ảnh ở vị trí đầu tiên.

Một nguyên nhân có thể là mô hình ưu tiên ngữ nghĩa giao thông chung thay vì kiểm tra đầy đủ các đối tượng bắt buộc trong câu truy vấn.

### 5.3. Lỗi của phương pháp Spatial Search

**Image ID:** `wiki_88416071`

**Phương pháp:** V3.

**Thứ hạng:** 1.

**Nhãn:** Negative.

Hình ảnh có người đi bộ băng qua làn đường. Mô hình đánh giá một cặp bounding box người và ô tô với điểm không gian tối đa.

Tuy nhiên, kết quả xác minh cho thấy hai đối tượng không đáp ứng tiêu chí tình huống.

Trường hợp này thể hiện hạn chế của việc suy luận quan hệ từ hình chiếu 2D.

### 5.4. Lỗi của phương pháp Hybrid 1

**Image ID:** `wiki_3825340`

**Phương pháp:** Hybrid 1.

**Thứ hạng:** 18.

**Nhãn:** Negative.

Người đi xe đạp xuất hiện trên lối đi được ngăn cách bằng hàng rào với các ô tô phía sau.

Dù hệ thống nhận diện được cả người và ô tô, các đối tượng không đáp ứng điều kiện liền kề do có sự ngăn cách trong cảnh.

Phương pháp hiện tại chưa xử lý đầy đủ thông tin vật cản và chiều sâu.

### 5.5. Hạn chế của dự án

- Quy mô dữ liệu còn nhỏ, gồm 200 ảnh.
- Chưa xác minh toàn bộ 160 ảnh Candidate.
- Mối quan hệ không gian chỉ được tính từ bounding box 2D.
- Chất lượng tìm kiếm phụ thuộc vào độ chính xác của YOLO.
- CLIP chưa xử lý tốt một số yêu cầu quan hệ cụ thể.
- Chưa đánh giá khả năng tổng quát hóa trên nhiều tình huống khác.
- Web Demo hiện hỗ trợ tình huống truy vấn đã khóa, chưa hỗ trợ đầy đủ truy vấn tùy ý.

### 5.6. Hướng phát triển

- Hoàn thành xác minh 71 ảnh Candidate còn lại.
- Rà soát các trường hợp Uncertain.
- Mở rộng nguồn dữ liệu và số lượng tình huống.
- Bổ sung các mẫu Hard Negative.
- Kết hợp thông tin chiều sâu và vật cản.
- Cải thiện khả năng nhận diện đối tượng nhỏ hoặc bị che khuất.
- Nghiên cứu mô hình tìm kiếm ngữ nghĩa có khả năng hiểu quan hệ đối tượng tốt hơn.
- Mở rộng ứng dụng web để hỗ trợ nhiều tình huống và truy vấn tự do.
- Kiểm tra hiệu quả trên tập dữ liệu độc lập lớn hơn.

---

## 6. Demo và đóng góp

### 6.1. Demo hệ thống

Ứng dụng web DriveSearch được xây dựng và khởi chạy trực tiếp ở chế độ chỉ đọc để trình diễn kết quả tìm kiếm và các chỉ số đánh giá.

Khởi chạy trực tiếp bằng script thống nhất:

```bash
bash scripts/run_demo.sh
```

- Frontend (Vite dev + proxy `/api`): `http://127.0.0.1:5173`
- Backend (FastAPI + giao diện build): `http://127.0.0.1:8000`

Các bước đã kiểm tra thực tế (build `frontend` bằng `tsc --noEmit && vite build`, kiểm thử tích hợp `tests/test_web_demo.py` và kiểm tra HTTP trực tiếp trên `/api/info`, `/api/search`, `/api/compare`, `/api/research`, `/api/dataset`, `/api/images/{iid}`, `/api/media/{iid}`, `/api/charts/{chart_id}`):

1. Khởi chạy đồng thời Backend FastAPI (`127.0.0.1:8000`) và Frontend Vite (`127.0.0.1:5173`).
2. Kiểm tra truy vấn chuẩn `A person next to a car` (tiếng Anh) và `Người ở cạnh ô tô` (tiếng Việt) trả cùng danh sách xếp hạng cho 6 phương pháp ở mức `Top 5`, `Top 10`, `Top 20`.
3. Kiểm tra phương pháp mặc định V1 Class Search trên nguồn Combined tại `K = 10`.
4. Kiểm tra chuyển đổi sang Hybrid 1 trên nguồn Combined và đối chiếu `Precision@10` qua `/api/compare`.
5. Kiểm tra lấy thông tin chi tiết khung hình (`/api/images/{iid}` kèm Bounding Box YOLO11n và `/api/media/{iid}`).
6. Kiểm tra đồng bộ số liệu bảng `Research Dashboard` với `results/candidate/candidate_metrics.json` và 7 biểu đồ PNG trong `results/ablation/charts/`.

Kết quả tham chiếu đã đối khớp:

| Phương pháp | Nguồn | K | Kết quả kỳ vọng |
|---|---|---:|---:|
| V1 | Combined | 10 | 7/10 – 70% |
| Hybrid 1 | Combined | 10 | 8/10 – 80% |
| V3 | BDD100K | 10 | 9/10 – 90% |

Ứng dụng cho phép trình diễn trực tiếp trên máy cục bộ theo hướng dẫn trong `DEMO_GUIDE.md` (ảnh chụp màn hình là minh chứng tùy chọn).

### 6.2. Phân công thành viên

| Thành viên | Mã học viên | Nội dung đóng góp |
|---|---|---|
| Hoàng Quảng Quyền | 2A202603082 | Phát triển pipeline xử lý dữ liệu, xây dựng các phương pháp tìm kiếm, thực hiện thực nghiệm, tích hợp Web Demo, quản lý mã nguồn và tổng hợp kết quả. |
| Hồ Đăng Mạnh | 2A202603092 | Tìm kiếm, thu thập dữ liệu hình ảnh giao thông và trực tiếp đánh giá thủ công ảnh theo tiêu chí xác minh của nhóm. |
| Phạm Gia Bách | 2A202603085 | Tìm kiếm, thu thập dữ liệu hình ảnh giao thông và trực tiếp đánh giá thủ công ảnh theo tiêu chí xác minh của nhóm. |

Nhóm gồm 3 thành viên, phối hợp thu thập dữ liệu, đánh giá thủ công hình ảnh, triển khai hệ thống và tổng hợp kết quả thực nghiệm.

### 6.3. Sản phẩm bàn giao

| Phase | Sản phẩm |
|---|---|
| Phase 1 | Quy trình thu thập và quản lý dữ liệu |
| Phase 2 | CLIP Embeddings và YOLO Detections |
| Phase 3 | Search Engine V1–V4 và kho dữ liệu cải tiến |
| Phase 4 | Công cụ xác minh, cấu hình tối ưu và kết quả Candidate |
| Phase 5 | Ablation Study, biểu đồ và báo cáo phân tích lỗi |
| Phase 6 | Mã nguồn ứng dụng web Frontend và Backend |

### 6.4. Tổng kết dự án

Qua sáu Phase triển khai, nhóm đã xây dựng được quy trình tìm kiếm tình huống giao thông từ mô tả ngôn ngữ tự nhiên, từ chuẩn bị dữ liệu đến xây dựng ứng dụng web trình diễn.

Dự án sử dụng kho dữ liệu 200 ảnh từ BDD100K và Wikimedia Commons, kết hợp CLIP, YOLO11n và các phương pháp suy luận không gian.

Trong sáu phương pháp được đánh giá, Hybrid 1 đạt Precision@20 cao nhất trên kho Candidate tổng hợp, với 15/20 ảnh đúng, tương ứng 75%. Kết quả này cao hơn 15 điểm phần trăm so với phương pháp đối chứng V1.

Kết quả cho thấy việc khai thác mối quan hệ giữa các đối tượng có tiềm năng cải thiện chất lượng tìm kiếm tình huống giao thông.

Dự án đồng thời cung cấp mã nguồn ứng dụng web để tích hợp và trình diễn kết quả nghiên cứu.

Trong giai đoạn tiếp theo, nhóm định hướng mở rộng dữ liệu, xác minh 71 trường hợp Candidate còn lại và cải thiện khả năng tìm kiếm đối với những mô tả tình huống phức tạp hơn.

---

## Tài liệu tham khảo

1. Repository DriveSearch:

https://github.com/quyenhoang0712/K5-L23-Day16-DriveSearch

2. Báo cáo kỹ thuật:

https://github.com/quyenhoang0712/K5-L23-Day16-DriveSearch/blob/main/REPORT.md

3. CLIP – Learning Transferable Visual Models From Natural Language Supervision:

https://proceedings.mlr.press/v139/radford21a.html

4. BDD100K Dataset:

https://github.com/bdd100k/bdd100k

5. Wikimedia Commons:

https://commons.wikimedia.org/

6. Cấu hình thực nghiệm:

https://github.com/quyenhoang0712/K5-L23-Day16-DriveSearch/blob/main/configs/search_locked.yaml

7. Tiêu chí xác minh:

https://github.com/quyenhoang0712/K5-L23-Day16-DriveSearch/blob/main/evaluation/relevance_guideline.md

8. Báo cáo Ablation Study:

https://github.com/quyenhoang0712/K5-L23-Day16-DriveSearch/blob/main/results/ablation/ablation_report.md

9. Báo cáo phân tích lỗi:

https://github.com/quyenhoang0712/K5-L23-Day16-DriveSearch/blob/main/results/ablation/error_analysis.md