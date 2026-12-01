# Phase 5 · Ablation Study

**V1 Class Search là phương pháp chính đã khóa.** Trên tập Combined Candidate, V1 truy hồi lần lượt 4, 7 và 12 ảnh Positive được xác nhận trong 5, 10 và 20 vị trí đầu tiên; trong khi Hybrid 1 truy hồi 4, 8 và 15 ảnh. Do đó, Hybrid 1 dẫn đầu 6 bảng xếp hạng đóng băng trên Candidate theo thứ tự ưu tiên cận dưới `P@10 → P@5 → P@20`, còn V1 thắng ở vòng chọn trên Development nhờ tiêu chí phân định phụ `P@5`. [Biên bản lựa chọn](../optimization/final_model_selection.md) · [Biên nhận khóa tham số](../optimization/parameter_lock.json)

## Toàn vẹn đầu vào & Phạm vi đánh giá

Tập dữ liệu chia gồm 40 ảnh Development và 160 ảnh Candidate, với số lượng cân bằng giữa BDD100K và Wikimedia Commons trong từng tập. Nghiên cứu kiểm tra chéo bản khóa tham số, `seed = 82`, manifest, mã băm mô hình và đặc trưng, metrics Development, lịch sử đánh giá private và mã kiểm tra của cả 6 bảng xếp hạng Candidate; đồng thời tái lập toàn bộ 108 ô Precision đã công bố từ danh sách image ID và quyết định đánh giá, cùng 9 ô từ thực nghiệm QuickGELU lưu trữ trên Development. Bảng mã kiểm tra SHA-256 đầu vào như sau: [Biên nhận xếp hạng](../candidate/ranking_summary.json) · [Metrics Candidate chính thức](../candidate/candidate_metrics.json)

| Tệp đầu vào | SHA-256 |
| --- | --- |
| Manifest | `de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b` |
| Locked YAML | `c45c298293f83ff77b07473746a53c6aa96b14c0a688b24d4a13d4c3c81d70a5` |
| Parameter lock | `d9eb8290088960a75a19d228cc89665002f5d31379bff7ddc095cb111b58d7e0` |
| Final development metrics | `3b29278c8cb6b96df9de2f8a4a2f9983cd706af850ab365529dd14c079687443` |
| Candidate ranking summary | `9b23d0bb9043fc820f0da0b1cc0c51164778cf85350cec31b8a98f603b4d51f8` |
| Candidate metrics | `1a5c6a6b938812c525bc8a4940279ab2b74955639195bcff732c4ded8b819dd9` |
| Private candidate review | `2d2e7c5d0e357d9f135b26f71be986c00257d52e0af9ad70813ab789cb1813ff` |

Lịch sử private ghi nhận quá trình đánh giá có hỗ trợ của AI trên các ảnh thuộc tập gộp, tiếp nối bằng xác nhận theo lô của người đánh giá được nêu tên (`Hoàng Quảng Quyền`). Biên nhận xác nhận ràng buộc tệp chờ ban đầu, snapshot AI-assisted và tệp đánh giá chính thức cuối cùng bằng SHA-256. Đúng 89 ID đã xác nhận trùng khớp với hợp của các Top-20 Combined và Top-20 từng nguồn trên cả 6 phương pháp (riêng Combined bao phủ 64 ID duy nhất); 71 dòng Candidate còn lại giữ trạng thái Pending. Tập Development có bộ đánh giá thủ công tách biệt đã hoàn tất.

Mọi Top-K đều giữ mẫu số `K`. Nhãn `Outside Scope` đóng góp giá trị 0. Khi có `U` ảnh `Uncertain` và `P` ảnh `Positive` xác nhận, trường Precision đơn trị được để trống và khoảng tương thích là `[P/K, (P+U)/K]`. Một nhãn chưa ngã ngũ xuất hiện đồng thời ở hai bảng xếp hạng sẽ nhận cùng giá trị trong mọi phép gán cặp. Thay đổi tuyệt đối là `100 × (new − old)` điểm phần trăm (`pp`); thay đổi tương đối là `100 × (new − old) / old` và được bỏ qua nếu mốc so sánh có thể bằng 0. Khoảng biến thiên biểu diễn bất định của nhãn; các so sánh mô tả này không khẳng định ý nghĩa thống kê. [135 phép đối chứng gồm cả cận tuyệt đối và tương đối](ablation_summary.csv)

## Precision trên Combined Candidate

| Phương pháp đã khóa | P@5 | P@10 | P@20 |
| --- | ---: | ---: | ---: |
| V1 Class Search · phương pháp chính | 0.80 | 0.70 | 0.60 |
| V2 CLIP Original | 0.00 | [0.20, 0.30] | [0.15, 0.25] |
| V3 Spatial Search | 0.60 | 0.40 | [0.60, 0.65] |
| V4 Original Hybrid | 0.80 | 0.70 | 0.70 |
| Prompt 4 · Optimized CLIP | [0.40, 0.60] | [0.50, 0.60] | [0.35, 0.40] |
| Hybrid 1 · Class + Spatial | 0.80 | **0.80** | **0.75** |

## A–D · So sánh các phương pháp đã khóa

Mỗi ô ghi thay đổi tuyệt đối theo điểm phần trăm, theo sau là thay đổi tương đối trong ngoặc đơn. Mũi tên chỉ rõ phương pháp làm Baseline đối chứng.

| Phép đối chứng | P@5 | P@10 | P@20 |
| --- | ---: | ---: | ---: |
| A · V1 → Hybrid 1 | 0 (0%) | +10 (+14.29%) | +15 (+25%) |
| B · V2 → Prompt 4 | [+40, +60] (undefined) | [+20, +40] ([+66.67%, +200%]) | [+10, +25] ([+40%, +166.67%]) |
| C · V4 → Hybrid 1 | 0 (0%) | +10 (+14.29%) | +5 (+7.14%) |
| D · V1 → V3 | −20 (−25%) | −30 (−42.86%) | [0, +5] ([0%, +8.33%]) |

**A.** Cả hai phương pháp đều tìm được 4 ảnh Positive trong 5 vị trí đầu, dù chỉ trùng nhau 3 image ID. Tại `K=20`, Hybrid 1 tăng thêm 3 ảnh Positive xác nhận: thành phần không gian trọng số `0.75` thưởng cho độ gần và giao nhau giữa các Bounding Box, còn thành phần lớp `0.25` dùng trung bình nhân độ tin cậy cho từng cặp; trong khi V1 sắp xếp theo tầng hiện diện lớp và độ tin cậy lớp nhỏ hơn. Mức tăng quan sát được đo lường hiệu quả thực tế của cấu hình kết hợp này. [So sánh Baseline và Hybrid 1](charts/02_class_and_spatial.png)

**B.** Với hàm kích hoạt GELU, cùng tập vector ảnh và phép đo cosine, việc đổi prompt từ “A person next to a car” sang “A street scene with a person beside a car.” giúp tăng cận Precision trên Combined ở mọi mốc `K`. Cải thiện tương đối tại `P@5` không xác định do V2 gốc có 0 ảnh đúng hoặc `Uncertain` trong Top-5. Riêng trên Wikimedia tại `K=20`, Prompt 4 đạt `0.35` so với `[0.35, 0.40]` của V2 gốc, cho thấy mức cải thiện chung không nhất thiết giữ nguyên ở mọi mốc cắt trong từng nguồn riêng lẻ. [So sánh ảnh hưởng của Prompt](charts/05_prompt_engineering.png)

**C.** Bộ trọng số theo thứ tự `CLIP / class / spatial` thay đổi từ `0.45 / 0.20 / 0.35` ở V4 sang `0.00 / 0.25 / 0.75` ở Hybrid 1. Vì cả ba hệ số thay đổi đồng thời nên phép đối chứng này không tách riêng được đóng góp của việc loại bỏ CLIP.

**D.** V3 đưa ít hơn V1 ba ảnh Positive xác nhận trong Top-10 (`4/10` so với `7/10`). Tại `K=20` cả hai cùng đạt 12 ảnh Positive xác nhận và V3 có thêm một mẫu chưa ngã ngũ. So sánh theo từng nguồn dưới đây cho thấy thứ tự xếp hạng thay đổi rõ rệt theo nguồn dữ liệu. [Biểu đồ 6 phương pháp](charts/01_candidate_precision.png)

## E · Development và Candidate

Bảng dưới đây cho biết Precision trên Combined Candidate trừ đi Precision trên Development (tính theo điểm phần trăm), so sánh cùng một phương pháp tại cùng mốc `K` trên hai tập tách biệt. Development phục vụ tinh chỉnh và chọn phương pháp; Candidate là đánh giá độc lập sau khi khóa tham số.

| Phương pháp | Δ P@5 | Δ P@10 | Δ P@20 |
| --- | ---: | ---: | ---: |
| V1 Class | 0 | [−20, −10] | [+5, +10] |
| V2 CLIP | 0 | [+10, +20] | [−5, +15] |
| V3 Spatial | [−20, 0] | [−50, −40] | [0, +15] |
| V4 Hybrid | [0, +20] | [−10, 0] | [+15, +20] |
| Prompt 4 | [−60, −20] | [−20, +10] | [−15, +5] |
| Hybrid 1 | [0, +20] | [−10, 0] | [+20, +25] |

V1 tái lập đúng `P@5 = 0.80` của Development. V3 giảm từ `[0.80, 0.90]` xuống `0.40` tại `P@10`. Hybrid 1 truy hồi 15 ảnh Positive ở `K=20` trên Candidate so với khoảng `10–11` trên Development. Sự khác biệt về kích thước tập, phân bố nguồn ở top đầu và tỷ lệ cảnh phù hợp góp phần tạo nên biến động chuyển giao sang bộ Candidate này. [Biểu đồ Development và Candidate](charts/04_development_candidate.png)

## Kết quả xuyên miền (Cross-domain)

| Tập & Nguồn | Số ảnh | Positive | Negative | Uncertain | Outside Scope | Pending |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development · BDD100K | 20 | 0 | 20 | 0 | 0 | 0 |
| Development · Wikimedia | 20 | 13 | 2 | 4 | 1 | 0 |
| Candidate · BDD100K | 80 | 9 | 31 | 4 | 0 | 36 |
| Candidate · Wikimedia | 80 | 23 | 21 | 1 | 0 | 35 |

| Phương pháp Candidate | BDD100K P@5 / P@10 / P@20 | Wikimedia P@5 / P@10 / P@20 |
| --- | --- | --- |
| V1 Class | 0.40 / 0.40 / 0.35 | 0.80 / 0.60 / 0.65 |
| V3 Spatial | 0.80 / 0.90 / 0.45 | 0.40 / 0.50 / [0.50, 0.55] |
| Hybrid 1 | 0.80 / 0.80 / 0.45 | 0.80 / 0.80 / 0.70 |

Các số liệu trong từng nguồn giữ nguyên thứ tự xếp hạng đóng băng sau khi lọc theo nguồn. Tại `K=10`, V3 tìm thấy 9 ảnh Positive xác nhận ở BDD100K và 5 ở Wikimedia; V1 tìm thấy lần lượt 4 và 6 ảnh. Top-10 Combined là một danh sách riêng chọn từ cả hai nguồn nên việc lấy trung bình Precision từng nguồn sẽ trả lời một câu hỏi khác. [Tất cả 6 phương pháp trên 3 phạm vi](charts/03_cross_domain.png)

Toàn bộ ảnh Positive của Development đều đến từ Wikimedia, trong khi đánh giá Candidate tìm thấy ảnh Positive ở cả hai nguồn. Tỷ lệ `9/44` và `23/45` chỉ mô tả phần đã được đánh giá của mỗi nguồn vì danh sách này phụ thuộc vào việc có ít nhất một phương pháp đưa vào Top-20. 89 nhãn gộp đủ để tính Precision@K của các phương pháp này, còn tỷ lệ xuất hiện thực tế trên toàn bộ 160 ảnh, `Recall@K` và `mAP` đòi hỏi nhãn cho cả kho. Các ví dụ BDD được chọn thường có góc kính lái hướng tới giao lộ xa hoặc dòng xe phía trước; các ví dụ Wikimedia có góc nhìn ven đường qua hàng rào hoặc cận cảnh người lái xe cạnh ô tô. Điều này phản ánh sự khác nhau về khung hình nhưng nghiên cứu chưa cô lập góc máy hay nguồn làm nguyên nhân duy nhất gây chênh lệch hiệu năng. [Bằng chứng các ca đã kiểm](error_analysis.md)

## F · GELU và QuickGELU trên Development

Kiểm định ghép cặp Phase 4.3 mã hóa cùng 40 ảnh và văn bản cố định với cùng checkpoint OpenAI, bước tiền xử lý và tokenizer; cả hai nhánh đều dùng cùng hàm kích hoạt thử nghiệm. Phase 5 đọc lại các bảng xếp hạng lưu trữ và đối chiếu Precision từ các quyết định trên Development.

| Phương pháp | GELU P@10 | QuickGELU P@10 | Thay đổi ghép cặp | Top-10 chung | Vị trí đổi / 40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 CLIP | 0.10 | 0.00 | −10 pp | 8/10 | 37/40 |
| Prompt 4 | [0.50, 0.70] | [0.60, 0.80] | +10 pp | 7/10 | 34/40 |
| V4 Hybrid | [0.70, 0.80] | [0.60, 0.70] | −10 pp | 9/10 | 29/40 |

`QuickGELU` khớp với kiến trúc huấn luyện gốc của checkpoint; tác động quan sát được tại `K=10` phụ thuộc vào từng prompt và phương pháp. Các cấu hình đối chứng CLIP đã khóa trên Candidate sử dụng cache `GELU`, do đó hiệu năng Candidate với `QuickGELU` chưa được đo đạc. [Cả ba mốc cắt K](charts/06_activation.png) · [Kiểm định kỹ thuật](../optimization/technical_audit.md)
