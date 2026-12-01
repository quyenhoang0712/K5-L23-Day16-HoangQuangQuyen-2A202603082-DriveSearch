# Phân tích lỗi trên tập Development · 30/11/2026

Bốn trang tổng hợp Top-10 đối chiếu trực tiếp xếp hạng V1–V4 ban đầu với kết quả đánh giá mù đã hoàn tất. Bản chụp CSV sử dụng tại đây có SHA-256 `935c5cfe074d97fdb599cb85b7d4aab190e3c588261ef51c80c399e4025895bb`. Mọi lượt rà soát về sau chỉ làm thay đổi số lượng nhãn đúng và Precision mà không làm thay đổi điểm truy hồi đã lưu.

## Biểu hiện các lỗi truy hồi

- **V2 thiên về ngữ cảnh giao thông chung:** 9 kết quả đầu của V2 đều là ảnh Negative từ BDD100K. Hạng 1 (`334a5532-626459bd`, cosine `0.294820`) là cảnh bãi đỗ xe nắng gắt qua kính lái; YOLO phát hiện 13 ô tô và 0 người. Trong Top-5 của V2 chỉ có duy nhất 1 ảnh chứa đủ cả hai lớp mục tiêu, và phải tới hạng 10 mới có mẫu Positive xác nhận đầu tiên. Ngược lại, `wiki_11297098` là một ảnh Positive xác nhận lại nằm ở hạng 37 của V2 và hạng 2 của V3. Embedding toàn cục có thể chấm điểm cao cho bối cảnh lái xe mà không định vị được cặp đứng cạnh nhau. [Contact sheet Top-10 V2](contact_sheets/top10_v2.png)
- **Đồng xuất hiện lớp giúp tìm đúng nhưng cũng kéo theo ảnh ngoài phạm vi:** Toàn bộ Top-10 của V1 đến từ Wikimedia: 8 Positive xác nhận, 1 Uncertain và 1 Outside Scope (`wiki_79893214`, V1 hạng 2, đạt điểm lớp cao nhưng người đánh giá xếp Outside Scope). Mặt khác, có 3 ảnh Positive xác nhận không có cặp YOLO `(person, car)` ở ngưỡng `0.25` (bao gồm `wiki_38359413`), giới hạn trần truy hồi của điều kiện bắt buộc cặp. [Contact sheet Top-10 V1](contact_sheets/top10_v1.png)
- **Giao nhau 2D dễ bão hòa:** 6 kết quả đầu của V3 đều đạt Spatial Score `1.0` với khoảng hở cạnh hộp bằng `0`, bao gồm 4 Positive xác nhận, 1 Uncertain và 1 Outside Scope. Trong cảnh đông đúc, cặp hộp có điểm cao nhất dễ chồng lấn trên mặt phẳng 2D dù quan hệ thực tế vẫn mơ hồ (ví dụ V3 chấm 10 cặp cho `wiki_71795049` nhưng người đánh giá chọn Uncertain). [Contact sheet Top-10 V3](contact_sheets/top10_v3.png)
- **Hybrid kế thừa cả hai hiệu ứng:** V4 ban đầu đặt `wiki_71795049` ở hạng 1 và ảnh Outside Scope ở hạng 4, còn hạng 10 là ảnh BDD100K Negative `92279158-82689284`. Khi bỏ thành phần CLIP trong cấu hình Hybrid được chọn, số ảnh Positive xác nhận trong Top-10 tăng từ 7 lên 8. Vì có 4 điểm lưới đồng hạng trên cả ba ngưỡng chọn nên phép thử này chưa xác định cực trị duy nhất. [Contact sheet Top-10 V4](contact_sheets/top10_v4.png)

## Ảnh hưởng của nguồn dữ liệu đến kết quả

Nhãn nguồn lấy từ `split_manifest.csv`; các bảng xếp hạng lọc theo nguồn giữ nguyên điểm số và thứ tự tương đối từ bảng Combined Development. Mỗi nguồn có đúng 20 ảnh nên các mốc `K = 5, 10, 20` đều hợp lệ. Khoảng `[cận dưới, cận trên]` biểu diễn biên độ Precision khi còn nhãn `Uncertain`.

| Tập Development | Positive | Negative | Uncertain | Outside Scope | Số ảnh có cả 2 lớp YOLO |
| --- | ---: | ---: | ---: | ---: | ---: |
| BDD100K, 20 ảnh | 0% | 100% | 0% | 0% | 4 |
| Wikimedia Commons, 20 ảnh | 65% | 10% | 20% | 5% | 12 |
| Combined, 40 ảnh | 32.5% | 55% | 10% | 2.5% | 16 |

| Phương pháp | Điểm TB BDD / Wikimedia | Combined P@10 | BDD P@10 | Wikimedia P@10 |
| --- | --- | --- | --- | --- |
| V1 class | 1.4973 / 2.2490 | [0.80, 0.90] | 0.00 | [0.80, 0.90] |
| V2 semantic | 0.2472 / 0.2233 | 0.10 | 0.00 | [0.60, 0.80] |
| V3 spatial | 0.0717 / 0.5724 | [0.80, 0.90] | 0.00 | [0.80, 0.90] |
| V4 hybrid | 0.3164 / 0.4459 | [0.70, 0.80] | 0.00 | [0.80, 0.90] |

Kết quả hạng 5 của V2 trên BDD đã đạt `0.255367`, cao hơn cả ảnh cao nhất của Wikimedia (`0.250928`). Đổi prompt sang “A street scene with a person beside a car.” đảo ngược hoàn toàn phân bố Top-5 từ 5 ảnh BDD sang 5 ảnh Wikimedia (gồm 4 Positive xác nhận và 1 Uncertain). V1 và V3 thưởng trực tiếp cho các detection mục tiêu và hình học cặp — vốn xuất hiện nhiều hơn ở Wikimedia trong mẫu 40 ảnh này; V4 kế thừa xu hướng đó. Vì sự khác biệt về bố cục, tần suất phát hiện cặp và tỷ lệ đúng gắn liền với từng nguồn, 20 ảnh BDD toàn Negative không đủ để đánh giá độ nhạy của phương pháp trên các cảnh BDD có người cạnh xe. Phân bố điểm đầy đủ nằm trong [domain_analysis.json](domain_analysis.json).

## Kiểm định triển khai CLIP

Chạy lại ngoại tuyến trên CPU sử dụng cùng kiến trúc OpenCLIP 2.32.0 `ViT-B-32` cho cả hai nhánh và trọng số OpenAI cache cục bộ (`SHA-256: e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`). Quy trình chuyển RGB, resize bicubic theo cạnh ngắn về 224, crop giữa `224×224` và chuẩn hóa kênh tái lập toàn bộ 40 vector ảnh Development trong sai số `1.8×10⁻⁷` mỗi thành phần (lưu ý crop giữa có thể cắt mất chi tiết rìa ở ảnh camera hành trình rộng, dù tác động riêng chưa được đo).

Tokenizer dùng ngữ cảnh 77 token; mã hóa lại chuỗi tiếng Anh đối chứng khớp cache văn bản trong `2.4×10⁻⁷` mỗi thành phần; chuẩn vector ảnh và chữ lệch không quá `1.2×10⁻⁷` so với 1.0. Sai số lớn nhất giữa điểm tích vô hướng và file CSV làm tròn 6 chữ số nhỏ hơn `4.84×10⁻⁷`.

Một giới hạn kỹ thuật còn tồn tại ở bước này: OpenCLIP ghi nhận checkpoint được huấn luyện bằng `QuickGELU` trong khi pipeline baseline mặc định dùng `GELU` ở cả hai nhánh. Toàn bộ thử nghiệm prompt giữ nguyên lựa chọn này để cô lập ảnh hưởng của câu truy vấn; tác động riêng của hàm kích hoạt được kiểm định ở Phase 4.3. [Chẩn đoán & mã kiểm tra thực nghiệm](optimization_summary.json)

## Các nhãn Uncertain ảnh hưởng tới Precision trên Development

| ID nhãn Uncertain | Các chỉ số Baseline bị ảnh hưởng |
| --- | --- |
| `wiki_71795049` | V1 tại 10/20, V2 tại 20, V3 và V4 tại 5/10/20 |
| `wiki_40887835` | V2 tại 20 |
| `wiki_146691467` | V3 tại 20 |
| `wiki_24321675` | Ngoài Top-20 Combined của cả 16 cấu hình thử nghiệm; vẫn ảnh hưởng Wikimedia P@20 |

Bản lưu đánh giá cũ từng ghi nhận 5 nhãn `Uncertain` (trong đó `wiki_11297098` đã chuyển thành Positive trong file CSV hiện hành). Mọi khoảng cận đều tính theo `Positive xác nhận / K` và `(Positive xác nhận + Uncertain) / K`; nhãn `Outside Scope` giữ nguyên hạng nhưng đóng góp 0 mẫu đúng.
