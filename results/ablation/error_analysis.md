# Phase 5 · Phân tích lỗi

Trong số 8 ảnh Negative được xác nhận thuộc Top-20 Combined Candidate của `V1`, cả 8 ảnh đều có sự xuất hiện rõ ràng của cả người và ô tô theo nhãn đánh giá. Với `V2` ban đầu, 9 trong số 15 ảnh Negative xác nhận chỉ có ô tô xuất hiện rõ ràng mà không có người. Đây là hai cơ chế thất bại khác nhau khi xếp hạng cao cho câu truy vấn “A person next to a car”. [Biểu đồ phân bố lỗi](charts/07_negative_composition.png)

## Phân bố kết quả Negative trong Top-20 Candidate

Số liệu dưới đây đếm số vị trí trong Top-20 Combined của từng phương pháp, phân nhóm theo trường hiện diện người/ô tô chính thức. Một ảnh có thể được tính ở mỗi phương pháp nếu cùng xuất hiện trong Top-20 của phương pháp đó. Cột `Uncertain` được trình bày tách riêng; không có ảnh `Outside Scope` hay `Pending` nào trong các lát cắt này.

| Phương pháp | Có cả người & ô tô, Negative | Chỉ có ô tô, Negative | Chỉ có người, Negative | Tổng Negative | Uncertain |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 Class | 8 | 0 | 0 | 8 | 0 |
| V2 CLIP | 6 | 9 | 0 | 15 | 2 |
| V3 Spatial | 7 | 0 | 0 | 7 | 1 |
| V4 Hybrid | 6 | 0 | 0 | 6 | 0 |
| Prompt 4 | 11 | 0 | 1 | 12 | 1 |
| Hybrid 1 | 5 | 0 | 0 | 5 | 0 |

Các thống kê trên hỗ trợ đếm lớp đối tượng nhìn thấy được chứ chưa đủ để kết luận tần suất che khuất, bỏ sót phát hiện hay nhầm lẫn phối cảnh trên toàn bộ kho dữ liệu. Các ca minh họa dưới đây được chọn để làm rõ những khác biệt đó, bao gồm 4 ảnh Negative xếp hạng cao, 2 ca `Uncertain` và 2 ảnh Positive xác nhận đứng ngoài Top-20. Thứ hạng tính từ 1 trong bảng xếp hạng Combined của từng tập tương ứng. [Bảng CSV ca lỗi kèm điểm số và đường dẫn](error_analysis.csv)

## Các ví dụ tiêu biểu đã đánh giá

| Ảnh, phương pháp & thứ hạng | Nhãn ghi nhận & bằng chứng | Diễn giải |
| --- | --- | --- |
| Candidate · Wikimedia · `wiki_88416071` · V3 #1 | **Negative.** Một người đi bộ đang băng qua làn đường thoáng; cột và biển báo che khuất một phần vỉa hè phía sau. V3 chấm 28 cặp Bounding Box người/ô tô và gán cặp cao nhất `1.00`. | Cặp đạt điểm 2D tối đa phù hợp với độ giao nhau trên hình chiếu; bằng chứng chưa khẳng định che khuất là nguyên nhân dẫn tới điểm số cao. |
| Candidate · Wikimedia · `wiki_133266521` · Prompt 4 #4 | **Negative.** Có người đứng gần lề đường; mô tả đánh giá ghi nhận một chiếc ô tô xanh rất nhỏ ở xa. YOLO phát hiện 1 người và 0 ô tô. | Việc có ô tô thật nhưng thiếu phát hiện chứng minh có ca bỏ sót detection ở ngưỡng đã khóa, nhiều khả năng do kích thước nhỏ; Prompt 4 chỉ dùng CLIP nên việc bỏ sót không quyết định thứ hạng này. |
| Candidate · BDD100K · `a463a36f-d81ea37e` · V2 #1 | **Negative.** Góc nhìn qua kính lái trên đường ướt có nhiều ô tô; người đánh giá ghi nhận không có người rõ ràng và YOLO phát hiện 6 ô tô. | CLIP ban đầu gán độ tương đồng cao nhất cho một cảnh giao thông thiếu hẳn một lớp bắt buộc; bối cảnh lái xe tổng quát có thể đóng góp vào điểm số, nhưng chỉ điểm cosine chưa đủ định vị vùng ảnh quyết định. |
| Candidate · Wikimedia · `wiki_3825340` · Hybrid 1 #18 | **Negative.** Người đi xe đạp trên làn riêng có hàng rào ngăn cách với ô tô phía sau. Detection ghi nhận 4 người, 3 ô tô và 3 xe đạp. | Việc chọn một cặp Bounding Box gần nhau xuyên qua hàng rào trên hình chiếu giải thích cho điểm số cao; bằng chứng trực quan xác nhận hai đối tượng bị ngăn cách trong cảnh này. |
| Candidate · Wikimedia · `wiki_84540226` · V3 #18 | **Uncertain.** Người, rào chắn và phương tiện xuất hiện gần nhau trên hình chiếu tại lối qua đường; đánh giá giữ nguyên trạng thái chưa rõ liền kề. Spatial Score = `1.00`. | Bounding Box 2D không phân giải được chiều sâu vật lý trong trường hợp này; đây là mẫu đóng góp khoảng `0.05` của V3 tại `P@20`, `[0.60, 0.65]`. |
| Candidate · BDD100K · `a91b7555-00000770` · Prompt 4 #3 | **Uncertain.** Đánh giá mô tả một bóng người rất nhỏ, mờ gần giao lộ xa. YOLO phát hiện 11 ô tô và 0 người. | Kích thước nhỏ hoặc độ mờ có thể giải thích việc bỏ sót detection và khiến phán đoán liền kề giữ ở mức bỏ ngỏ; ảnh này tạo ra khoảng `[0.40, 0.60]` tại Combined `P@5` của Prompt 4. |
| Candidate · Wikimedia · `wiki_146431746` · V2 #62 | **Positive.** Người đội mũ bảo hiểm đi xe máy cạnh ô tô; ảnh rơi ra ngoài Top-20 của V2 gốc. | Người đi xe máy cạnh ô tô đáp ứng tiêu chí tình huống; mức độ ảnh hưởng của cách diễn đạt prompt lên điểm số riêng của ca này chưa được tách biệt. |
| Development · Wikimedia · `wiki_38359413` · V3 #25 | **Positive.** Đánh giá ghi nhận có người và ô tô cạnh nhau; detection lưu trữ gồm người, xe buýt và xe tải với 0 ô tô. V3 đạt `0.00`. | Quy tắc chấm điểm yêu cầu đúng cặp `(person, car)` nên giải thích được điểm `0.00`; nguyên nhân YOLO bỏ sót ô tô trong ca này vẫn bỏ ngỏ. |

Hai trang contact sheet cục bộ đặt toàn bộ khung hình (thu nhỏ không cắt xén) cạnh mã ID, quyết định đánh giá, phương pháp, thứ hạng, quan sát và diễn giải; các file này gộp ảnh từ BDD100K và Wikimedia với điều khoản phân phối khác nhau nên được giữ lại cục bộ trong thư mục gitignored. [Sheet 1 cục bộ](contact_sheets/reviewed_cases_1.png) · [Sheet 2 cục bộ](contact_sheets/reviewed_cases_2.png)
