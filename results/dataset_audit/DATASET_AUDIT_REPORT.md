# Báo cáo kiểm định ngữ nghĩa dữ liệu — Day16-DriveSearch

> **Phạm vi kiểm định & Nguyên tắc toàn vẹn:** Toàn bộ các phase sau Development Phase 3 được tạm dừng tại thời điểm kiểm định. Mã kiểm tra Manifest giữ nguyên (`manifest_unchanged: true`), `parameters_locked: false`, không truy cập `evaluation/private/candidate_annotations.json` và **không** tự tạo kết quả xác minh trực quan.

---

## 1. Xác minh nguồn, giấy phép, Manifest & quy tắc lựa chọn (180 ảnh COCO ban đầu)

| Hạng mục kiểm tra | Kết quả xác minh |
| --- | --- |
| Bộ dữ liệu nguồn | COCO 2017 Validation (`val2017`, tổng 5.000 ảnh) |
| Seed lấy mẫu & Chia tập | `seed = 82` -> **36** ảnh `development` (`20.0%`) + **144** ảnh `candidate` (`80.0%`) |
| SHA-256 của `data/metadata/manifest.csv` | `e94983fec31f920b60bde6728959e1a9bfd1d88377a41a8b85a594c153e0235c` (**không đổi**) |
| Giấy phép hợp lệ | `CC BY 2.0`: **122**; `CC BY-SA 2.0`: **58** (100% cho phép ghi công / ShareAlike) |
| Xác minh tác giả qua Flickr oEmbed | **180 / 180** (`100%` đã xác minh) |
| Cách ly HOLD (`data/metadata/hold_manifest.csv`) | **41** ảnh bị cách ly (`oembed_http_404` và thiếu tác giả EXIF) |
| Quy tắc lọc | Có ít nhất 1 annotation COCO thuộc `{car, truck, bus, motorcycle, bicycle}`, không lọc theo tình huống `person next to car` hoặc mô tả caption |

---

## 2. Điểm yếu của bộ lọc chỉ dựa trên lớp phương tiện hiện tại

Việc lọc COCO 2017 `val2017` chỉ dựa trên sự xuất hiện của `{car, truck, bus, motorcycle, bicycle}` bộc lộ nhiều hạn chế cấu trúc đối với **Đề B (tìm tình huống hiếm trong bối cảnh giao thông đường bộ)**:

1. **Lệch miền ảnh đời thường:** COCO `val2017` xuất phát từ ảnh chụp Flickr thông thường thay vì camera hành trình hay camera giao thông; mọi bối cảnh có xe ngẫu nhiên (công viên, sân thể thao, vỉa hè, triển lãm ô tô trong nhà, bảo tàng, phong cảnh) đều lọt qua bộ lọc.
2. **Ảnh cận cảnh & cắt rời ngữ cảnh:** Các khung hình cận cảnh đồng hồ đỗ xe, cản xe hoặc xe máy đang đỗ kích hoạt nhãn phương tiện nhưng thiếu bối cảnh giao thông hay tương tác giữa các chủ thể.
3. **Mật độ cặp mục tiêu thấp (`A person next to a car`):** Theo dự đoán YOLO11n Phase 2 trên **36 ảnh Development** ([`manifest_and_filter_audit.json`](manifest_and_filter_audit.json)):
   - `both_person_and_car`: **14 / 36 (38.9%)**
   - `car_without_person`: **8 / 36 (22.2%)**
   - `person_without_car`: **10 / 36 (27.8%)**
   - `neither_person_nor_car` (chỉ có bus/truck/motorcycle/bicycle): **4 / 36 (11.1%)**
   - Như vậy **61.1% (22/36)** tập Development thậm chí không có cặp `(person, car)` do YOLO phát hiện trước cả bước đánh giá quan hệ liền kề.
4. **Suy giảm số lượng mẫu sau xác minh quyền:** Kiểm tra nghiêm ngặt `CC BY 2.0` / `CC BY-SA 2.0` + Flickr oEmbed thu hẹp 870 ảnh giao thông COCO xuống 221 mẫu Tier-1 và còn **180** ảnh xác minh (36 Dev / 144 Cand), hạn chế sức mạnh thống kê với tình huống hiếm.
5. **Chồng lấn miền tiền huấn luyện:** Cả COCO `val2017` lẫn tập huấn luyện của YOLO11n (`train2017`) đều thuộc cùng phân phối Flickr COCO, và OpenAI CLIP ViT-B/32 được huấn luyện trên tập dữ liệu web WIT-400M.

---

## 3. Contact Sheets kiểm định & Bảng kiểm tra trực quan

> [!NOTE]
> Bảy tệp contact sheet dưới đây là **minh chứng lịch sử của giai đoạn kiểm định COCO ban đầu**, trước đây chỉ lưu trữ cục bộ (gitignored) và đã được dọn bỏ khỏi môi trường chạy chính thức sau khi chuyển hoàn toàn sang bộ dữ liệu BDD100K + Wikimedia Commons ở Phase 3.2. Các đường dẫn được giữ nguyên dạng tham chiếu tên tệp để truy vết lịch sử báo cáo.

- **Contact sheet Development mù COCO (12 ảnh/trang, sắp xếp theo thứ tự `seed = 82`, ẩn hoàn toàn điểm số và thứ hạng — minh chứng lịch sử đã lưu trữ cục bộ):**
  - `contact_sheets/dev_all_page_1.png` (`#1`–`#12`)
  - `contact_sheets/dev_all_page_2.png` (`#13`–`#24`)
  - `contact_sheets/dev_all_page_3.png` (`#25`–`#36`)
- **Top-5 kết quả Development theo từng phương pháp trên COCO (tách biệt khỏi bộ review mù — minh chứng lịch sử đã lưu trữ cục bộ):**
  - `contact_sheets/top5_by_method/top5_v1_class_search.png`
  - `contact_sheets/top5_by_method/top5_v2_clip_semantic.png`
  - `contact_sheets/top5_by_method/top5_v3_spatial.png`
  - `contact_sheets/top5_by_method/top5_v4_hybrid.png`
- **Bảng kiểm tra trực quan (`PENDING_USER_AUDIT` — không tự điền nhãn):**
  - [`development_audit_sheet.csv`](development_audit_sheet.csv) — bao gồm đủ 7 tiêu chí:
    1. `is_road_traffic_scene` (Cảnh giao thông đường bộ)
    2. `is_indoor_or_exhibition` (Cảnh trong nhà hoặc triển lãm)
    3. `is_vehicle_closeup` (Ảnh cận cảnh phương tiện)
    4. `has_person_and_car` (Có người và ô tô)
    5. `is_person_next_to_car_visual` (Người thực sự ở cạnh ô tô theo tiêu chí thị giác)
    6. `is_suitable_hard_negative` (Mẫu âm phù hợp)
    7. `is_out_of_scope` (Ảnh ngoài phạm vi nghiên cứu)

---

## 4. So sánh các bộ dữ liệu giao thông chuyên biệt công khai

Bản đối chiếu có cấu trúc đầy đủ được lưu trong [`traffic_datasets_comparison.json`](traffic_datasets_comparison.json):

| Bộ dữ liệu | Cổng chính thức | Giấy phép | Khả năng tải từng phần | Mức độ phù hợp Đề B |
| --- | --- | --- | --- | --- |
| **BDD100K** | `http://bdd-data.berkeley.edu` / `https://www.bdd100k.com` | **UC Berkeley / BDD100K License** (miễn phí cho nghiên cứu & giáo dục phi thương mại; thương mại cần BDD/BAIR Commons hoặc OTL) | **Có** — chia module; có thể tải `100k_images_val.zip` (~700–900 MB, 10.000 khung hình val 720p) + nhãn `det_20` val mà không cần gói train >7 GB | **CAO** — cảnh đường phố/cao tốc thực từ camera hành trình qua nhiều điều kiện thời tiết & ngày/đêm; không có nhiễu trong nhà/công viên; phù hợp tình huống giao thông hiếm |
| **KITTI** | `http://www.cvlibs.net/datasets/kitti/` | **CC BY-NC-SA 3.0** (phi thương mại, ShareAlike, yêu cầu đăng ký) | **Hạn chế** — `data_object_image_2.zip` là gói đơn khối ~12.2–12.6 GB (14.999 ảnh) | **TRUNG BÌNH-THẤP** — cảnh đường thật nhưng hẹp miền ban ngày tại Karlsruhe, dung lượng lớn (~12 GB), giấy phép NC |
| **Cityscapes** | `https://www.cityscapes-dataset.com/` | **Custom Non-Commercial** (Daimler / MPI / TU Darmstadt; cấm thương mại, **cấm phân phối lại**, cần đăng nhập) | **Hạn chế** — `leftImg8bit_trainvaltest.zip` ~11–12 GB yêu cầu đăng nhập | **TRUNG BÌNH** — mật độ người/xe cao nhưng tệp tải nặng ~11–12 GB sau đăng nhập, chủ yếu đô thị châu Âu ban ngày và điều khoản cấm chia sẻ |

---

## 5. Khuyến nghị lịch sử: Giữ COCO hay Thay thế / Bổ sung

**Quá trình kiểm định này chưa sửa đổi dữ liệu.** Căn cứ vào kết quả phân tích cấu trúc (tại thời điểm chờ kiểm định trực quan trên `development_audit_sheet.csv`):

1. **Lý do COCO `val2017` thuần túy yếu về tính hợp lệ miền giao thông:**
   - Lọc chỉ theo nhãn phương tiện giữ lại quá nhiều cảnh ngoài đường bộ và chỉ còn 36 Dev / 144 Cand sau xác minh CC-BY/BY-SA + Flickr, với 61.1% tập Development thiếu cặp YOLO `(person, car)`.
2. **Quy tắc ra quyết định khuyến nghị:**
   - **Nếu bắt buộc giấy phép dùng thương mại (`CC BY` / `CC BY-SA`):** Giữ COCO dạng lọc kỹ bối cảnh kết hợp bổ sung nguồn CC-BY đường phố.
   - **Nếu môi trường Lab (`Lab AI20K`) cho phép dùng giấy phép nghiên cứu phi thương mại BDD100K của UC Berkeley và kiểm định cho thấy nhiễu ngoài đường lớn trong COCO:** Chuyển sang sử dụng **BDD100K** (sau này đã thực hiện ở Phase 3.2 với 100 BDD100K Images 10K + 100 Wikimedia Commons).
   - **Không chọn KITTI hoặc Cityscapes** làm bộ thay thế chính trên cấu hình Apple M1 8GB trừ khi cần nhãn 3D/stereo hoặc phân mảnh đa giác từng pixel do gói dữ liệu nguyên khối ~11–12.6 GB và miền cảnh hẹp.
