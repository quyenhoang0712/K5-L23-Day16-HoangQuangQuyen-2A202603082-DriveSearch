# Kiểm định nguồn gốc & Giấy phép — Day16-DriveSearch (Phase 4.1)

- **Manifest SHA-256:** `de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b`

## 1. Tập BDD100K (`100` ảnh: `20` Dev / `80` Cand)
- **Giấy phép:** UC Berkeley / BDD100K License (`https://doc.bdd100k.com/license.html`) — miễn phí cho mục đích học tập, nghiên cứu và phi lợi nhuận; sử dụng thương mại yêu cầu tư cách thành viên BDD/BAIR Commons hoặc cấp phép UC Berkeley OTL.
- **Có tệp `LICENSE.md` cục bộ:** `True`

### Kiểm tra kết nối các máy chủ Mirror
- `official_portal` (`https://bdd-data.berkeley.edu/`): reachable=`False`, status=`None`
- `official_license` (`https://doc.bdd100k.com/license.html`): reachable=`False`, status=`None`
- `official_homepage` (`https://www.bdd100k.com/`): reachable=`False`, status=`None`
- `legacy_dl_server` (`http://dl.yf.io/bdd100k/`): reachable=`True`, status=`200`

### Các thông tin còn thiếu / hạn chế được ghi nhận minh bạch
- Nguồn gốc gói nén ban đầu: `BDD100K_Day16_100_images.zip` được cung cấp cục bộ dưới dạng tập con lấy mẫu sẵn 100 ảnh; tại bước Phase 4.1 chưa đối chiếu trực tiếp checksum với tệp nén đầy đủ 100K từ `bdd-data.berkeley.edu` (sau đó đã xác minh đầy đủ `100/100` bằng SHA-256 ở Phase 3.3 qua `dl.yf.io/bdd100k/` và Dataset Ninja `10K`).
- Ghi chú trong `SOURCE_README.md`: dòng 3 ghi `'BDD100K: Images 10K'` bên cạnh tiêu đề `'Images 100K'`; `source_archive_path` trong manifest dùng `train/img/*.jpg` và `val/img/*.jpg`.
- Bộ metadata thời gian video/thuộc tính từng ảnh gốc của BDD100K (JSON thời tiết/khung cảnh/khung giờ từ `det_20/labels`) không đi kèm trong tệp ZIP 100 ảnh.
- Hạn chế thương mại: BDD100K License cho phép tự do sử dụng trong giáo dục, nghiên cứu và phi lợi nhuận, còn mục đích thương mại bị giới hạn cho thành viên BDD/BAIR Commons hoặc theo thỏa thuận UC Berkeley OTL.

## 2. Tập Wikimedia Commons (`100` ảnh: `20` Dev / `80` Cand)
- **Xác minh mật mã SHA-1 qua API:** `100 / 100`
- **Giấy phép cho phép dùng thương mại:** `100 / 100`
- **Số lượng có điều khoản ShareAlike (`BY-SA`):** `56`
- **Số lỗi metadata giấy phép từng ảnh:** `0`
- **Phân bố giấy phép:** `{'CC BY-SA 3.0': 16, 'CC0': 17, 'CC BY-SA 4.0': 30, 'CC BY 2.0': 12, 'CC BY 3.0': 6, 'CC BY-SA 2.0': 8, 'CC BY 4.0': 6, 'Public domain': 2, 'CC BY 3.0 de': 1, 'CC BY-SA 3.0 it': 1, 'CC BY-SA 2.5': 1}`
