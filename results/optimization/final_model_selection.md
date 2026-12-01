# Kết quả lựa chọn cuối cùng trên tập Development · 30/11/2026

**Phương pháp chính được đề xuất: V1 Class Search (YOLO11n).** Phép so sánh đăng ký trước tối đa hóa cận dưới của số lượng Positive xác nhận tại `K = 10`, rồi đến `K = 5`, rồi đến `K = 20`. Trong số 6 phương pháp finalist, `V1`, `V3` và cấu hình Hybrid tối ưu cùng truy hồi được 8 ảnh Positive xác nhận trong 10 kết quả đầu tiên; riêng trong 5 vị trí đầu, `V1` đạt 4 ảnh đúng trong khi `V3` và Hybrid tối ưu đạt 3 ảnh đúng, do đó tiêu chí thứ hai quyết định chọn **V1**.

| Phương pháp trên Development | P@5 | P@10 | P@20 |
| --- | --- | --- | --- |
| V1 Class Search | **0.80** | [0.80, 0.90] | [0.50, 0.55] |
| Original V2 CLIP | 0.00 | 0.10 | [0.10, 0.20] |
| Optimized V2 prompt | [0.80, 1.00] | [0.50, 0.70] | [0.35, 0.50] |
| V3 Spatial Search | [0.60, 0.80] | [0.80, 0.90] | [0.50, 0.60] |
| Original V4 Hybrid | [0.60, 0.80] | [0.70, 0.80] | [0.50, 0.55] |
| Optimized hybrid | [0.60, 0.80] | [0.80, 0.90] | [0.50, 0.55] |

Giá trị đơn biểu thị Precision chính thức khi Top-K không chứa mẫu mơ hồ; cặp trong ngoặc biểu thị `[Positive xác nhận / K, (Positive xác nhận + Uncertain) / K]`. Nhãn `Outside Scope` giữ nguyên vị trí xếp hạng và đóng góp 0. Top-10 của V1 gồm 8 Positive, 1 Outside Scope và 1 Uncertain (`wiki_71795049`). Do Development dùng chung cho tinh chỉnh và chạy lại cuối cùng, các số liệu này phản ánh đúng tập tinh chỉnh đó.

## Thành phần theo nguồn dữ liệu

| Nguồn | Số ảnh | Positive | Negative | Uncertain | Outside Scope |
| --- | ---: | ---: | ---: | ---: | ---: |
| BDD100K | 20 | 0 | 20 | 0 | 0 |
| Wikimedia Commons | 20 | 13 | 2 | 4 | 1 |
| Combined | 40 | 13 | 22 | 4 | 1 |

Top-5 của V2 gốc gồm 5 ảnh Negative từ BDD100K (điểm cosine trung bình `0.2472` trên BDD so với `0.2233` trên Wikimedia). Với câu prompt tối ưu, điểm trung bình đổi thành `0.2357` và `0.2480`, đưa cả 5 kết quả cao nhất về Wikimedia. YOLO phát hiện đủ cả hai lớp mục tiêu trên 4 ảnh BDD và 12 ảnh Wikimedia. Trên riêng Wikimedia, V1 đạt `P@10 = [0.80, 0.90]` so với `[0.60, 0.80]` của V2 gốc; trên riêng BDD, Precision của cả 6 phương pháp đều bằng 0 ở mọi mốc `K` do cả 20 ảnh BDD Development đều là Negative. Thành phần nguồn khác nhau về cả bố cục cảnh lẫn tỷ lệ mẫu đúng nên không thể quy kết thiên lệch nhân quả chỉ từ phân bố thứ hạng.

## Cấu hình trình xác nhận (trước khi khóa ở Phase 4.4)

- **Bài toán & Bộ xếp hạng chính:** Truy vấn “A person next to a car” với lớp mục tiêu `person` và `car`, sử dụng detection YOLO11n tại ngưỡng tin cậy `0.25` và `NMS IoU = 0.45`; thứ tự xếp hạng theo tier, điểm số, tổng số detection, chỉ số hòa theo seed và `image_id`.
- **Đối chứng ngữ nghĩa & không gian:** Prompt tối ưu `"A street scene with a person beside a car."` cho V2 tối ưu; giữ nguyên prompt tiếng Anh gốc và pipeline `GELU` cho các đối chứng ban đầu; giữ nguyên ngưỡng person/car của V3 ở `0.25`, `edge_distance_decay = 0.75`, `min_vertical_overlap = 0.15` và trọng số hình học `0.50 / 0.30 / 0.20`.
- **Đối chứng Hybrid:** Trọng số đề xuất là `0.00 CLIP`, `0.25 Class Confidence` và `0.75 Spatial`; giữ `0.45 / 0.20 / 0.35` làm đối chứng gốc. Cả V1, V3 và Hybrid đề xuất đều độc lập với hàm kích hoạt của CLIP.
- **Chia tập & Trạng thái khóa:** `seed = 82`, `K = 5 / 10 / 20`, chia tập `40 / 160` với mã băm Manifest `de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b`. Tại thời điểm bản nháp này, cả config lẫn JSON đều ghi `parameters_locked: false` (sau đó được khóa chính thức ở Phase 4.4).

Bản nháp máy đọc được lưu đầy đủ mã băm checkpoint, tham số tiền xử lý, quy tắc đồng hạng, digest đầu vào và định nghĩa cả 6 phương pháp. [Cấu hình tìm kiếm](../../configs/search_final.yaml) · [Bản nháp khóa tham số](parameter_lock_draft.json) · [Kiểm định kỹ thuật](technical_audit.md)
