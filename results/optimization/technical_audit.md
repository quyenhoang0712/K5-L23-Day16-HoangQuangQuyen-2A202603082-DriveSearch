# Kiểm định kỹ thuật Phase 4.3 · 30/11/2026

**Checkpoint OpenAI ViT-B/32 kỳ vọng hàm kích hoạt `QuickGELU` ở cả hai nhánh.** Lượt chạy OpenCLIP lịch sử trước đó sử dụng `GELU`. Cả hai kiến trúc nạp cùng một bộ tensor trọng số do hàm kích hoạt không chứa trọng số học được. Phiên bản tham chiếu của OpenAI dùng `x × sigmoid(1.702 × x)` trong các tầng MLP Transformer, và danh bạ OpenCLIP 2.32.0 đánh dấu trọng số `ViT-B-32` OpenAI được huấn luyện bằng `QuickGELU`. [Mã tham chiếu OpenAI CLIP](https://github.com/openai/CLIP/blob/main/clip/model.py) · [Danh bạ checkpoint OpenCLIP 2.32.0](https://github.com/mlfoundations/open_clip/blob/v2.32.0/src/open_clip/pretrained.py)

## Thực nghiệm ghép cặp trên tập Development

Cả hai lượt chạy đều nạp tệp checkpoint cục bộ `open_clip_model.safetensors` (`SHA-256: e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`). Kiểm tra lúc thực thi xác nhận `ViT-B-32` có 12 block ảnh `GELU` và 12 block văn bản `GELU`, còn `ViT-B-32-quickgelu` có 12 block `QuickGELU` trên mỗi nhánh; số chiều embedding (`512`), kích thước kiến trúc, tiền xử lý và token ID trùng khớp hoàn toàn. Mỗi lượt tự mã hóa lại 40 ảnh Development và 2 câu prompt cố định trên CPU ở chế độ suy luận (các vector thử nghiệm chỉ giữ trong bộ nhớ).

Quy trình tiền xử lý ảnh sử dụng hệ màu RGB, resize bicubic theo cạnh ngắn về 224, crop giữa `224 × 224` và chuẩn hóa kênh theo OpenAI; tokenizer dùng độ dài ngữ cảnh 77. Chạy lại `GELU` tái tạo vector ảnh Development lưu sẵn trong sai số `1.79 × 10⁻⁷` mỗi thành phần và giữ nguyên toàn bộ thứ tự ID của V2/V4 ban đầu; tệp embedding gốc bảo toàn SHA-256 `9032cd2e76fa5203f3b579c7923f40c191fafb6a9ff411a4e6230fb51d1ea393`.

| Phương pháp & Hàm kích hoạt | P@5 | P@10 | P@20 |
| --- | --- | --- | --- |
| Original V2 · GELU | 0.00 | 0.10 | [0.10, 0.20] |
| Original V2 · QuickGELU | 0.00 | 0.00 | [0.10, 0.20] |
| Optimized V2 · GELU | [0.80, 1.00] | [0.50, 0.70] | [0.35, 0.50] |
| Optimized V2 · QuickGELU | [0.60, 1.00] | [0.60, 0.80] | [0.45, 0.60] |
| Original V4 · GELU | [0.60, 0.80] | [0.70, 0.80] | [0.50, 0.55] |
| Original V4 · QuickGELU | [0.40, 0.60] | [0.60, 0.70] | [0.50, 0.55] |

Các khoảng trong ngoặc biểu diễn biên độ Precision theo nhãn đánh giá thủ công lưu trữ. V2 ban đầu và V4 ban đầu sử dụng prompt `"A person next to a car"`; V2 tối ưu sử dụng `"A street scene with a person beside a car."`. Bộ trọng số Hybrid gốc `0.45 / 0.20 / 0.35`, ngưỡng và quy tắc đồng hạng giữ nguyên hoàn toàn giữa hai lượt chạy.

| Phương pháp | Số ảnh đổi hạng / 40 | Top‑5 / 10 / 20 ID trùng | Hệ số Spearman ρ | Mức dịch chuyển hạng lớn nhất |
| --- | ---: | --- | ---: | ---: |
| Original V2 | 37 | 4 / 8 / 19 | 0.946529 | 11 |
| Optimized V2 | 34 | 4 / 7 / 18 | 0.869418 | 16 |
| Original V4 | 29 | 4 / 9 / 19 | 0.980675 | 6 |

`QuickGELU` loại bỏ ảnh Positive xác nhận duy nhất của V2 đối chứng khỏi Top-10; còn với câu truy vấn tối ưu, `QuickGELU` đưa thêm ảnh Positive thứ 6 vào Top-10 nhưng làm giảm số ảnh Positive trong Top-5 từ 4 xuống 3. Như vậy việc đổi hàm kích hoạt có tác động đo được và phụ thuộc vào câu prompt trên tập này; riêng V1, V3 và Hybrid không CLIP chỉ phụ thuộc vào đặc trưng YOLO. Toàn bộ danh sách ID, điểm số và chỉ báo bất định nằm trong [final_development_metrics.json](final_development_metrics.json).

## Hệ quả đối với bản nháp khóa tham số

V1 hoàn toàn độc lập với CLIP. Bản nháp giữ nguyên `GELU` để bảo toàn tính nhất quán với các phép đối chứng CLIP đã đăng ký, đồng thời lưu `QuickGELU` như một thực nghiệm kiểm tra độ nhạy theo đúng kiến trúc checkpoint. Nếu áp dụng `QuickGELU` về sau, cần trích xuất lại đồng bộ embedding ảnh và vector truy vấn dưới một khóa cache riêng và kiểm tra lại toàn bộ replay trước khi đánh giá Candidate; tệp embedding 200 ảnh hiện hành sử dụng đặc trưng `GELU`.

Quá trình lựa chọn và suy luận ghép cặp chỉ sử dụng ảnh và nhãn đánh giá Development; bộ kiểm tra dữ liệu chuẩn đối chiếu toàn vẹn tệp trên 200 ảnh của manifest mà không đọc nhãn liên quan hay điểm truy hồi. [Bản nháp khóa tham số](parameter_lock_draft.json)
