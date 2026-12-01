# Dataset Semantic Audit Report — Day16-DriveSearch

> **Audit Scope & Integrity Guardrails:** All phases after Phase 3 development are paused. Manifest checksums remain unchanged (`manifest_unchanged: true`), `parameters_locked: false`, `evaluation/private/candidate_annotations.json` was **not** accessed, and **zero** visual verification results have been fabricated.

---

## 1. Verification of Source, Licenses, Manifest & Selection Rules (180 Active Images)

| Check Item | Verified Result |
| --- | --- |
| Source Dataset | COCO 2017 Validation (`val2017`, 5,000 images total) |
| Sampling Seed & Split | `seed = 82` -> **36** `development` (`20.0%`) + **144** `candidate` (`80.0%`) |
| Manifest SHA-256 (`data/metadata/manifest.csv`) | `e94983fec31f920b60bde6728959e1a9bfd1d88377a41a8b85a594c153e0235c` (**unchanged**) |
| Active Licenses | `CC BY 2.0`: **122**; `CC BY-SA 2.0`: **58** (100% permissive Attribution / ShareAlike) |
| Flickr oEmbed Author Attribution | **180 / 180** (`100%` verified) |
| HOLD Quarantine (`data/metadata/hold_manifest.csv`) | **41** images quarantined (`oembed_http_404` & no EXIF author) |
| Selection Rule | Presence of >= 1 COCO annotation in `{car, truck, bus, motorcycle, bicycle}`, zero filtering by `person next to car` or captions |

---

## 2. Weaknesses of the Current Category-Only Filter

Filtering COCO 2017 `val2017` solely by `{car, truck, bus, motorcycle, bicycle}` has structural weaknesses for **Topic B (rare situation retrieval in road traffic contexts)**:

1. **Consumer Photo Domain Mismatch:** COCO `val2017` consists of general Flickr photos, not traffic/dashcam cameras. Any scene with an incidental vehicle (e.g., parks, sports fields, sidewalks, indoor auto exhibitions/museums, scenic landscapes) passes the filter even when the scene is not a road traffic scene.
2. **Close-Ups & Non-Interaction Crops:** Tight shots of a parking meter, vehicle bumper, or parked motorcycle trigger vehicle classes without capturing traffic context or multi-actor situations.
3. **Low Pair Density for Target Scenario (`A person next to a car`):** Based solely on Phase 2 YOLO11n predictions on the **36 development images** ([`manifest_and_filter_audit.json`](manifest_and_filter_audit.json)):
   - `both_person_and_car`: **14 / 36 (38.9%)**
   - `car_without_person`: **8 / 36 (22.2%)**
   - `person_without_car`: **10 / 36 (27.8%)**
   - `neither_person_nor_car` (only bus/truck/motorcycle/bicycle): **4 / 36 (11.1%)**
   - Thus **61.1% (22/36)** of the development set lacks even a YOLO-detected `(person, car)` pair before visual adjacency is judged.
4. **Pool Attrition Under Strict Attribution:** Strict `CC BY 2.0` / `CC BY-SA 2.0` + Flickr oEmbed verification reduced 870 COCO traffic images to 221 Tier-1 candidates and **180** final verified images (only 36 dev / 144 candidate), constraining statistical power for rare situations.
5. **Pretrained Domain Overlap:** Both COCO `val2017` and YOLO11n's training split (`train2017`) come from the same COCO Flickr distribution, and OpenAI CLIP ViT-B/32 was trained on WIT-400M web image-text pairs.

---

## 3. Generated Contact Sheets & Blind Visual Inspection Sheet

- **Blind Development Contact Sheets (12 images/page, sorted in `seed = 82` review order, zero scores/ranks):**
  - [`contact_sheets/dev_all_page_1.png`](contact_sheets/dev_all_page_1.png) (`#1`–`#12`)
  - [`contact_sheets/dev_all_page_2.png`](contact_sheets/dev_all_page_2.png) (`#13`–`#24`)
  - [`contact_sheets/dev_all_page_3.png`](contact_sheets/dev_all_page_3.png) (`#25`–`#36`)
- **Top-5 Development Results by Method (separated from blind review sheets):**
  - [`contact_sheets/top5_by_method/top5_v1_class_search.png`](contact_sheets/top5_by_method/top5_v1_class_search.png)
  - [`contact_sheets/top5_by_method/top5_v2_clip_semantic.png`](contact_sheets/top5_by_method/top5_v2_clip_semantic.png)
  - [`contact_sheets/top5_by_method/top5_v3_spatial.png`](contact_sheets/top5_by_method/top5_v3_spatial.png)
  - [`contact_sheets/top5_by_method/top5_v4_hybrid.png`](contact_sheets/top5_by_method/top5_v4_hybrid.png)
- **Visual Audit Checklist Table (`PENDING_USER_AUDIT` — no fabricated labels):**
  - [`development_audit_sheet.csv`](development_audit_sheet.csv) — includes all 7 criteria:
    1. `is_road_traffic_scene` (Cảnh giao thông đường bộ)
    2. `is_indoor_or_exhibition` (Cảnh trong nhà hoặc triển lãm)
    3. `is_vehicle_closeup` (Ảnh cận cảnh phương tiện)
    4. `has_person_and_car` (Có người và ô tô)
    5. `is_person_next_to_car_visual` (Người thực sự ở cạnh ô tô theo tiêu chí thị giác)
    6. `is_suitable_hard_negative` (Mẫu âm phù hợp)
    7. `is_out_of_scope` (Ảnh ngoài phạm vi nghiên cứu)

---

## 4. Public Traffic-Specialized Datasets Comparison

Full structured comparison saved in [`traffic_datasets_comparison.json`](traffic_datasets_comparison.json):

| Dataset | Official Portal | License | Partial Download Capability | Suitability for Topic B |
| --- | --- | --- | --- | --- |
| **BDD100K** | `http://bdd-data.berkeley.edu` / `https://www.bdd100k.com` | **UC Berkeley / BDD100K License** (free for non-commercial research & education; commercial requires BDD/BAIR Commons or OTL) | **Yes** — modular archives; `100k_images_val.zip` (~700–900 MB, 10,000 val keyframes at 720p) + `det_20` val labels downloadable without 7+ GB train set | **HIGH** — authentic road/highway/city dashcam scenes across weather & day/night; zero indoor/park noise; supports rare traffic situations (dashcam ego viewpoint only) |
| **KITTI** | `http://www.cvlibs.net/datasets/kitti/` | **CC BY-NC-SA 3.0** (non-commercial, ShareAlike, registration required) | **Limited** — `data_object_image_2.zip` is ~12.2–12.6 GB monolithic archive (14,999 images) | **MEDIUM-LOW** — real street scenes, but narrow daytime Karlsruhe domain, heavy ~12 GB download, NC license |
| **Cityscapes** | `https://www.cityscapes-dataset.com/` | **Custom Non-Commercial** (Daimler / MPI / TU Darmstadt; no commercial use, **no redistribution**, login required) | **Limited** — `leftImg8bit_trainvaltest.zip` is ~11–12 GB monolithic archive behind login | **MEDIUM** — high pedestrian/vehicle density, but ~11–12 GB login-gated download, primarily daytime European cities, strict no-redistribution clause |

---

## 5. Recommendation: Keep COCO vs. Replace / Augment

**No data has been modified by this audit.** Based on structural audit findings (and pending the user's visual counts in `development_audit_sheet.csv`):

1. **Why Pure Uncurated COCO `val2017` Is Weak for Traffic-Domain Validity:**
   - Category-only filtering admits incidental non-road scenes (parks, sports fields, close-ups, indoor scenes) and leaves only 36 development / 144 candidate images after strict CC-BY/BY-SA + Flickr verification, with 61.1% of development images lacking a YOLO `(person, car)` pair.
2. **Recommended Decision Rule After User Visual Audit:**
   - **If commercial-safe `CC BY` / `CC BY-SA` licensing is mandatory (or non-dashcam street/CCTV viewpoints are essential):** **Keep COCO only as a scene-curated subset** (explicitly tagging and excluding out-of-scope / non-road images during a dedicated dataset curation revision, or supplementing with other CC-BY road sources).
   - **If non-commercial academic/lab research (`Lab AI20K`) permits UC Berkeley's BDD100K License AND the user's visual audit shows substantial out-of-scope / non-road noise in COCO `dev_all_page_1..3.png`:** **Migrate to (or add as primary traffic benchmark) `BDD100K` sampled from `100k_images_val.zip` (~700–900 MB, 10,000 road images)**, which eliminates off-road/indoor/toy noise, improves rare-traffic-scenario relevance, and removes COCO `train2017` / `val2017` domain coupling with YOLO11n.
   - **Do NOT choose KITTI or Cityscapes** as the primary replacement for Apple M1 8GB lightweight selective retrieval unless 3D/stereo/pixel-polygon labels are specifically required, due to their ~11–12.6 GB monolithic archives, registration gates, and narrower daytime geographic domains.
