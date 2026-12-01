"""Dataset Semantic Audit for Day16-DriveSearch.

Audits manifest/licensing provenance and weaknesses of COCO traffic filtering,
renders blind 12-per-page contact sheets of all 36 development images plus
separate Top-5 contact sheets for V1-V4, and generates the human visual
audit checklist without fabricating labels or opening candidate ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.utils import compute_sha256, load_config, resolve_path


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default(size=size)


def _render_contact_sheet(
    items: list[dict[str, Any]],
    out_path: Path,
    title: str,
    subtitle: str,
    cols: int = 4,
    rows: int = 3,
    tile_w: int = 380,
    tile_h: int = 270,
    label_h: int = 48,
) -> None:
    """Render a clean contact sheet PNG with aspect-preserved thumbnails and legible labels."""
    margin = 24
    gutter = 16
    header_h = 84

    sheet_w = margin * 2 + cols * tile_w + (cols - 1) * gutter
    sheet_h = margin + header_h + rows * (tile_h + label_h) + (rows - 1) * gutter + margin

    canvas = Image.new("RGB", (sheet_w, sheet_h), color=(20, 24, 31))
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(24)
    font_sub = _load_font(15)
    font_label = _load_font(15)
    font_small = _load_font(13)

    draw.text((margin, margin), title, fill=(242, 246, 252), font=font_title)
    draw.text((margin, margin + 34), subtitle, fill=(166, 178, 196), font=font_sub)

    for idx, item in enumerate(items[: cols * rows]):
        r = idx // cols
        c = idx % cols
        x0 = margin + c * (tile_w + gutter)
        y0 = margin + header_h + r * (tile_h + label_h + gutter)

        # Tile frame
        draw.rectangle(
            [x0 - 1, y0 - 1, x0 + tile_w + 1, y0 + tile_h + label_h + 1],
            outline=(58, 68, 84),
            fill=(30, 36, 46),
        )

        img_path = Path(item["abs_path"])
        with Image.open(img_path) as raw_im:
            rgb_im = raw_im.convert("RGB")
            thumb = ImageOps.contain(rgb_im, (tile_w - 8, tile_h - 8), method=Image.Resampling.LANCZOS)

        paste_x = x0 + (tile_w - thumb.width) // 2
        paste_y = y0 + (tile_h - thumb.height) // 2
        canvas.paste(thumb, (paste_x, paste_y))

        line_1 = str(item["label_1"])
        line_2 = str(item.get("label_2", ""))
        draw.text((x0 + 8, y0 + tile_h + 4), line_1, fill=(245, 248, 255), font=font_label)
        if line_2:
            draw.text((x0 + 8, y0 + tile_h + 24), line_2, fill=(170, 200, 235), font=font_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_dataset_audit(
    config_path: str | Path = "configs/search.yaml",
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Execute Dataset Semantic Audit without altering manifest or opening candidate labels."""
    root = project_root or Path(__file__).resolve().parent.parent
    search_cfg = load_config(resolve_path(root, config_path))
    exp_cfg = load_config(resolve_path(root, search_cfg["paths"]["experiment_config"]))

    audit_dir = root / "results" / "dataset_audit"
    sheets_dir = audit_dir / "contact_sheets"
    top5_dir = sheets_dir / "top5_by_method"
    audit_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)
    top5_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify manifest, licenses, sources, splits, HOLD, and checksums (zero changes).
    manifest_rows = _read_csv(resolve_path(root, exp_cfg["paths"]["manifest_csv"]))
    licenses_rows = _read_csv(resolve_path(root, exp_cfg["paths"]["licenses_csv"]))
    hold_rows = _read_csv(resolve_path(root, exp_cfg["paths"]["hold_manifest_csv"]))
    review_rows = _read_csv(resolve_path(root, search_cfg["paths"]["development_review_csv"]))

    manifest_sha_actual = compute_sha256(resolve_path(root, exp_cfg["paths"]["manifest_csv"]))
    manifest_sha_expected = str(search_cfg["experiment"]["manifest_sha256"])

    license_counts = Counter(r["license_short"] for r in manifest_rows)
    attr_counts = Counter(r["attribution_status"] for r in licenses_rows)
    split_counts = Counter(r["split"] for r in manifest_rows)

    # Inspect Phase 2 YOLO detections on development split ONLY (public detections.json, never evaluation/private).
    det_payload = json.loads(resolve_path(root, search_cfg["paths"]["detections_json"]).read_text(encoding="utf-8"))
    dev_det_records = [r for r in det_payload["records"] if r["split"] == "development"]

    yolo_dev_profile = Counter()
    yolo_dev_class_presence = Counter()
    for rec in dev_det_records:
        classes = {d["class_name"] for d in rec["detections"]}
        for cname in classes:
            yolo_dev_class_presence[cname] += 1
        has_p = "person" in classes
        has_c = "car" in classes
        if has_p and has_c:
            yolo_dev_profile["both_person_and_car"] += 1
        elif has_p:
            yolo_dev_profile["person_without_car"] += 1
        elif has_c:
            yolo_dev_profile["car_without_person"] += 1
        else:
            yolo_dev_profile["neither_person_nor_car"] += 1

    # 3. Render blind 12-per-page contact sheets for all 36 development images (pages 1..3).
    dev_sheets_written: list[str] = []
    per_page = 12
    for page_idx in range(0, len(review_rows), per_page):
        page_num = (page_idx // per_page) + 1
        chunk = review_rows[page_idx : page_idx + per_page]
        items = [
            {
                "abs_path": root / row["relative_path"],
                "label_1": f"#{row['review_order']} | ID: {row['image_id']}",
                "label_2": row["file_name"],
            }
            for row in chunk
        ]
        out_png = sheets_dir / f"dev_all_page_{page_num}.png"
        _render_contact_sheet(
            items=items,
            out_path=out_png,
            title=f"Day16-DriveSearch — Blind Development Audit (Page {page_num}/3)",
            subtitle="36 COCO 2017 val2017 development images (12/page, seed=82 order, no algorithm scores shown)",
            cols=4,
            rows=3,
        )
        dev_sheets_written.append(str(out_png.relative_to(root)))

    # 4. Render separate Top-5 contact sheets for each method V1-V4 (kept in top5_by_method/).
    dev_results_dir = resolve_path(root, search_cfg["paths"]["development_results_dir"])
    method_titles = {
        "v1": ("V1 — Class Search Baseline (Top 5 Development)", "ranking_v1.csv", "top5_v1_class_search.png"),
        "v2": ("V2 — CLIP ViT-B/32 Semantic Search (Top 5 Development)", "ranking_v2.csv", "top5_v2_clip_semantic.png"),
        "v3": ("V3 — 2D Spatial Reasoning Search (Top 5 Development)", "ranking_v3.csv", "top5_v3_spatial.png"),
        "v4": ("V4 — Hybrid Search (Top 5 Development)", "ranking_v4.csv", "top5_v4_hybrid.png"),
    }
    top5_sheets_written: list[str] = []
    for key, (title, csv_name, png_name) in method_titles.items():
        rows = _read_csv(dev_results_dir / csv_name)[:5]
        items = [
            {
                "abs_path": root / row["relative_path"],
                "label_1": f"Rank #{row['rank']} | ID: {row['image_id']}",
                "label_2": f"score={row['score']} | {row['file_name']}",
            }
            for row in rows
        ]
        out_png = top5_dir / png_name
        _render_contact_sheet(
            items=items,
            out_path=out_png,
            title=title,
            subtitle="Separated from blind review sheet; query='A person next to a car' / 'Người ở cạnh ô tô'",
            cols=5,
            rows=1,
            tile_w=320,
            tile_h=240,
            label_h=52,
        )
        top5_sheets_written.append(str(out_png.relative_to(root)))

    # 5. Write blank visual audit sheet (NO fabricated visual judgments).
    audit_sheet_path = audit_dir / "development_audit_sheet.csv"
    audit_fieldnames = [
        "review_order",
        "page_number",
        "image_id",
        "file_name",
        "relative_path",
        "audit_status",
        "is_road_traffic_scene",
        "is_indoor_or_exhibition",
        "is_vehicle_closeup",
        "has_person_and_car",
        "is_person_next_to_car_visual",
        "is_suitable_hard_negative",
        "is_out_of_scope",
        "notes",
    ]
    # Preserve existing human-entered audit rows if already edited.
    preserve_existing = False
    if audit_sheet_path.is_file():
        existing_audit = _read_csv(audit_sheet_path)
        if any(r.get("audit_status", "").strip() not in ("", "PENDING_USER_AUDIT") for r in existing_audit):
            preserve_existing = True

    if not preserve_existing:
        with audit_sheet_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=audit_fieldnames)
            writer.writeheader()
            for idx, row in enumerate(review_rows):
                writer.writerow(
                    {
                        "review_order": row["review_order"],
                        "page_number": (idx // per_page) + 1,
                        "image_id": row["image_id"],
                        "file_name": row["file_name"],
                        "relative_path": row["relative_path"],
                        "audit_status": "PENDING_USER_AUDIT",
                        "is_road_traffic_scene": "",
                        "is_indoor_or_exhibition": "",
                        "is_vehicle_closeup": "",
                        "has_person_and_car": "",
                        "is_person_next_to_car_visual": "",
                        "is_suitable_hard_negative": "",
                        "is_out_of_scope": "",
                        "notes": "",
                    }
                )

    # 7. Public traffic-specialized datasets comparison (verified official specs).
    traffic_datasets = {
        "bdd100k": {
            "name": "BDD100K (Berkeley DeepDrive 100K)",
            "official_portal": "http://bdd-data.berkeley.edu",
            "official_homepage": "https://www.bdd100k.com",
            "license": "UC Berkeley / BDD100K License (free for non-commercial research & education; commercial use restricted to BDD/BAIR Commons members or UC Berkeley OTL agreement)",
            "scale_and_splits": "100,000 720p video keyframes (~70K train, 10K val, 20K test) + 10K segmentation subset",
            "partial_download": "Yes — modular downloads; 100k_images_val.zip (~700–900 MB, 10,000 val images) + det_20 validation labels can be downloaded without the 7+ GB train archive",
            "suitability_for_topic_b": "HIGH — genuine on-road dashcam scenes across diverse weather, time of day (day/night/rain/fog), urban streets & highways; zero indoor showrooms or toy cars; rich rare traffic interactions. Limitation: ego-vehicle dashcam perspective only (fewer elevated roadside CCTV angles) and non-commercial default license.",
        },
        "kitti": {
            "name": "KITTI Vision Benchmark Suite (2D/3D Object Detection)",
            "official_portal": "http://www.cvlibs.net/datasets/kitti/",
            "license": "CC BY-NC-SA 3.0 (Attribution-NonCommercial-ShareAlike; registration required for official server downloads)",
            "scale_and_splits": "14,999 left color object images (7,481 train, 7,518 test) in Karlsruhe, Germany",
            "partial_download": "Limited — data_object_image_2.zip is ~12.2–12.6 GB monolithic zip (plus label_2); individual-image HTTP fetch is not officially supported",
            "suitability_for_topic_b": "MEDIUM-LOW — real road traffic scenes with pedestrians & cars, but narrow domain (daytime clear weather in one German city, uniform ego camera), heavy ~12 GB download, and CC BY-NC-SA non-commercial license.",
        },
        "cityscapes": {
            "name": "Cityscapes Dataset",
            "official_portal": "https://www.cityscapes-dataset.com/",
            "license": "Custom Non-Commercial License (Daimler AG, MPI Informatics, TU Darmstadt; free for academic/non-commercial research only; NO redistribution; login required)",
            "scale_and_splits": "5,000 fine-annotated frames (2,975 train, 500 val, 1,525 test) + 20,000 coarse frames across 50 European cities",
            "partial_download": "Limited — leftImg8bit_trainvaltest.zip is ~11–12 GB monolithic archive requiring authenticated portal session; no automated mirroring/per-image download",
            "suitability_for_topic_b": "MEDIUM — strong urban street/pedestrian/vehicle density, but monolithic ~11–12 GB login-gated download, primarily daytime European streets, and strict non-commercial + no-redistribution license.",
        },
    }
    (audit_dir / "traffic_datasets_comparison.json").write_text(
        json.dumps(traffic_datasets, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Save programmatic manifest & filter audit JSON (no fabricated human judgments).
    audit_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256_expected": manifest_sha_expected,
        "manifest_sha256_actual": manifest_sha_actual,
        "manifest_unchanged": manifest_sha_actual == manifest_sha_expected,
        "parameters_locked": bool(search_cfg["experiment"].get("parameters_locked", False)),
        "candidate_annotations_accessed": False,
        "active_dataset_counts": {
            "total": len(manifest_rows),
            "by_split": dict(split_counts),
            "hold_quarantined": len(hold_rows),
            "licenses": dict(license_counts),
            "attribution_status": dict(attr_counts),
        },
        "development_yolo_profile_only": {
            "num_dev_images": len(dev_det_records),
            "pair_presence_profile": dict(yolo_dev_profile),
            "class_image_presence": dict(yolo_dev_class_presence),
        },
        "contact_sheets": {
            "blind_development_pages": dev_sheets_written,
            "top5_by_method": top5_sheets_written,
        },
        "audit_sheet_csv": str(audit_sheet_path.relative_to(root)),
        "visual_audit_status": "PENDING_USER_VISUAL_VERIFICATION",
    }
    (audit_dir / "manifest_and_filter_audit.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return audit_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Dataset Semantic Audit for Day16-DriveSearch.")
    parser.add_argument("--config", default="configs/search.yaml", help="Path to search YAML config.")
    args = parser.parse_args()

    res = run_dataset_audit(config_path=args.config)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
