"""Phase 3.2 dataset replacement & quality control pipeline for Day16-DriveSearch.

Processes staged archives:
- BDD100K_Day16_100_images.zip (data/staging/bdd100k_day16)
- images.zip verified via Wikimedia Commons API (data/staging/images_zip)

Runs Pillow verification, SHA-256 & pHash deduplication, resolution/blur/
brightness/occlusion quality screening, road-traffic context filtering,
video/burst sequence isolation across splits, quarantine, contact sheet
generation, and full metadata/manifest replacement.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.audit_dataset import _render_contact_sheet
from src.utils import compute_sha256, phash_hamming_distance, verify_and_hash_image

# Visual & metadata-verified exclusions from Wikimedia Commons staging (paintings,
# postage stamps, historical pre-digital archives, cropped duplicate, non-traffic portraits/crowds).
WIKIMEDIA_EXCLUSIONS: dict[str, str] = {
    "wiki_804779.jpg": "artwork_painting_ca1803",
    "wiki_1350613.jpg": "artwork_painting_1880s",
    "wiki_1350708.jpg": "artwork_painting_1897",
    "wiki_63592977.jpg": "artwork_drawing_c1925",
    "wiki_66366501.jpg": "postage_stamp_scan_1979",
    "wiki_69625802.jpg": "non_traffic_mural_pedestrian_alley",
    "wiki_112030661.jpg": "artwork_oil_painting_1920",
    "wiki_3608750.jpg": "historical_archival_photo_pre1930",
    "wiki_36907792.jpg": "historical_archival_photo_1930s",
    "wiki_36907805.jpg": "historical_archival_photo_1930s",
    "wiki_52318812.jpg": "historical_archival_postcard",
    "wiki_63639322.jpg": "historical_archival_photo_1946",
    "wiki_89025371.jpg": "historical_archival_photo",
    "wiki_91871751.jpg": "historical_archival_photo",
    "wiki_92695624.jpg": "historical_museum_archive_photo",
    "wiki_92726510.jpg": "historical_museum_archive_photo",
    "wiki_92777070.jpg": "historical_museum_archive_photo",
    "wiki_98075302.jpg": "historical_museum_archive_photo",
    "wiki_150609979.jpg": "historical_archival_photo_1967",
    "wiki_478214.jpg": "historical_archival_photo_vintage",
    "wiki_130087127.jpg": "cropped_duplicate_of_wiki_79893002",
    "wiki_70198127.jpg": "non_road_snow_park_footpath_aerial",
    "wiki_15870907.jpg": "portrait_closeup_non_traffic_focus",
    "wiki_74148585.jpg": "portrait_back_closeup_cat_non_traffic_focus",
    "wiki_75021349.jpg": "non_road_festival_crowd_tents",
    "wiki_156443475.jpg": "non_road_night_building_concert_crowd",
}


def _wikimedia_series_group(file_name: str, title: str) -> str:
    """Group Wikimedia burst/same-location sequence shots so they never split across dev/cand."""
    t = title.lower()
    if "december 2017 in tel aviv" in t or "october 2016 in tel aviv" in t:
        m = re.search(r"(20\d{6})", t)
        return f"wiki_telaviv_{m.group(1)}" if m else "wiki_telaviv"
    if "dansaert" in t:
        return "wiki_brussels_dansaert"
    if "dom vračarske" in t:
        return "wiki_belgrade_vracar"
    if "aus sydney, central business district" in t:
        return "wiki_sydney_cbd"
    if "länsi-pasila" in t:
        return "wiki_helsinki_pasila"
    if "cathedral village regina" in t:
        return "wiki_regina_cathedral"
    if "wellington, 2013" in t:
        return "wiki_wellington_2013"
    if "lisbon" in t and "2008" in t:
        return "wiki_lisbon_2008"
    return f"wiki_single_{file_name}"


def _compute_qc_metrics(image_path: Path, width: int, height: int) -> dict[str, Any]:
    """Compute blur (Laplacian var), mean luminance, extreme dark/bright ratios, and occlusion edge density."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError(f"OpenCV failed to decode image: {image_path}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 720.0 / max(width, height))
    gray_r = cv2.resize(gray, (max(1, int(width * scale)), max(1, int(height * scale)))) if scale < 1.0 else gray

    lap_var = float(cv2.Laplacian(gray_r, cv2.CV_64F).var())
    mean_lum = float(gray.mean())
    frac_dark = float((gray < 10).mean())
    frac_bright = float((gray > 245).mean())

    # Check if center region has near-zero texture (severe lens/wall/dashboard occlusion).
    edges = cv2.Canny(gray_r, 50, 150)
    edge_density = float((edges > 0).mean())
    h_r, w_r = gray_r.shape
    center_crop = gray_r[h_r // 4 : (3 * h_r) // 4, w_r // 4 : (3 * w_r) // 4]
    center_std = float(center_crop.std())

    return {
        "laplacian_var": round(lap_var, 2),
        "mean_luminance": round(mean_lum, 2),
        "frac_near_black": round(frac_dark, 4),
        "frac_near_white": round(frac_bright, 4),
        "edge_density": round(edge_density, 4),
        "center_std": round(center_std, 2),
    }


def _wikimedia_license_terms(license_short: str, license_url: str) -> dict[str, Any]:
    low = license_short.lower()
    is_cc0_or_pd = "cc0" in low or "public domain" in low
    is_sa = "by-sa" in low
    return {
        "license_id": license_short,
        "license_name": f"Wikimedia Commons — {license_short}",
        "license_short": license_short,
        "license_url": license_url or "https://commons.wikimedia.org/wiki/Commons:Licensing",
        "usage_terms": (
            f"Verified via Wikimedia Commons API ({license_short}); free to use/share/adapt with attribution where required."
            if not is_cc0_or_pd
            else f"Verified via Wikimedia Commons API ({license_short}); public domain / no copyright restrictions."
        ),
        "attribution_required": not is_cc0_or_pd,
        "commercial_use_allowed": True,
        "derivatives_allowed": True,
        "share_alike_required": is_sa,
    }


def _clear_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for item in path.iterdir():
        if item.is_file() and item.name != ".gitkeep":
            item.unlink()


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_phase32_replacement(
    project_root: Path | None = None,
    seed: int = 82,
    phash_threshold: int = 6,
    activate: bool = True,
) -> dict[str, Any]:
    """Screen staging datasets, quarantine rejections, build 40/160 split, and replace active COCO data."""
    root = project_root or Path(__file__).resolve().parent.parent
    bdd_stage = root / "data" / "staging" / "bdd100k_day16"
    wiki_stage = root / "data" / "staging" / "images_zip"
    wiki_meta_path = root / "data" / "staging" / "images_zip_wikimedia_metadata.json"

    if not bdd_stage.is_dir() or not wiki_meta_path.is_file():
        raise FileNotFoundError("Staged datasets missing in data/staging/.")

    wiki_meta = json.loads(wiki_meta_path.read_text(encoding="utf-8"))
    bdd_manifest = list(csv.DictReader((bdd_stage / "data" / "metadata" / "manifest.csv").open("r", encoding="utf-8")))

    candidates: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    quarantine_dir = root / "data" / "quarantine" / "images"
    _clear_dir(quarantine_dir)

    qc_stats_by_source: dict[str, dict[str, Any]] = {
        "bdd100k": {"input_count": 0, "corrupted": 0, "qc_rejected": 0, "dup_rejected": 0, "eligible": 0},
        "wikimedia": {"input_count": 0, "corrupted": 0, "qc_rejected": 0, "dup_rejected": 0, "eligible": 0},
    }

    # 1. Process BDD100K staging (100 images)
    for row in bdd_manifest:
        qc_stats_by_source["bdd100k"]["input_count"] += 1
        src_path = bdd_stage / row["relative_path"]
        img_id = row["image_id"]
        try:
            info = verify_and_hash_image(src_path, expected_width=int(row["width"]), expected_height=int(row["height"]))
            qc = _compute_qc_metrics(src_path, info.width, info.height)
        except Exception as exc:
            qc_stats_by_source["bdd100k"]["corrupted"] += 1
            quarantine_rows.append(
                {
                    "image_id": img_id,
                    "file_name": row["file_name"],
                    "dataset_source": "BDD100K",
                    "quarantine_path": "",
                    "reason": f"corrupted_image:{exc}",
                }
            )
            continue

        # Technical QC screen (night scenes with observable content & edge_density > 0.01 are kept!)
        reject_reason = None
        if min(info.width, info.height) < 320:
            reject_reason = f"low_resolution_{info.width}x{info.height}"
        elif qc["laplacian_var"] < 20.0:
            reject_reason = f"severe_blur_laplacian_{qc['laplacian_var']}"
        elif qc["frac_near_white"] > 0.60:
            reject_reason = f"severe_overexposure_{qc['frac_near_white']}"
        elif qc["center_std"] < 6.0 and qc["edge_density"] < 0.005:
            reject_reason = "severe_occlusion_or_blank_frame"

        if reject_reason:
            qc_stats_by_source["bdd100k"]["qc_rejected"] += 1
            q_dest = quarantine_dir / row["file_name"]
            shutil.copy2(src_path, q_dest)
            quarantine_rows.append(
                {
                    "image_id": img_id,
                    "file_name": row["file_name"],
                    "dataset_source": "BDD100K",
                    "quarantine_path": str(q_dest.relative_to(root)),
                    "reason": reject_reason,
                }
            )
            continue

        video_group = f"bdd_{img_id.split('-')[0]}"
        candidates.append(
            {
                "image_id": img_id,
                "file_name": row["file_name"],
                "stage_path": src_path,
                "dataset_source": "BDD100K",
                "source_label": "BDD100K (user-provided subset; LICENSE.md included)",
                "source_split": row["source_split"],
                "original_split": row["split"],  # preserves 'development' (train) and 'candidate' (val)
                "source_archive": "BDD100K_Day16_100_images.zip",
                "source_archive_path": row["source_archive_path"],
                "source_url": row["source_url"],
                "description_url": "https://doc.bdd100k.com/license.html",
                "video_or_series_group": video_group,
                "info": info,
                "qc": qc,
                "license": {
                    "license_id": "BDD100K-License",
                    "license_name": "UC Berkeley / BDD100K License",
                    "license_short": "BDD100K License",
                    "license_url": row["license_url"],
                    "usage_terms": "UC Berkeley / BAIR Open Research Commons: free for educational, research, and non-profit purposes; commercial use restricted to BDD/BAIR Commons members or UC Berkeley OTL.",
                    "attribution_required": True,
                    "commercial_use_allowed": False,
                    "derivatives_allowed": True,
                    "share_alike_required": False,
                    "author_name": "UC Berkeley / BDD100K Consortium (Yu et al., CVPR 2020)",
                    "attribution_status": "verified_archive_license_md",
                },
            }
        )

    # 2. Process Wikimedia Commons staging (128 images)
    for pid, meta in sorted(wiki_meta.items(), key=lambda x: int(x[0])):
        qc_stats_by_source["wikimedia"]["input_count"] += 1
        fname = meta["file_name"]
        img_id = f"wiki_{pid}"
        src_path = wiki_stage / fname

        if meta.get("missing") or not meta.get("sha1_match") or not meta.get("license_short"):
            qc_stats_by_source["wikimedia"]["qc_rejected"] += 1
            q_dest = quarantine_dir / fname
            shutil.copy2(src_path, q_dest)
            quarantine_rows.append(
                {
                    "image_id": img_id,
                    "file_name": fname,
                    "dataset_source": "Wikimedia Commons",
                    "quarantine_path": str(q_dest.relative_to(root)),
                    "reason": "unverified_license_or_sha1_mismatch",
                }
            )
            continue

        try:
            info = verify_and_hash_image(src_path)
            qc = _compute_qc_metrics(src_path, info.width, info.height)
        except Exception as exc:
            qc_stats_by_source["wikimedia"]["corrupted"] += 1
            quarantine_rows.append(
                {
                    "image_id": img_id,
                    "file_name": fname,
                    "dataset_source": "Wikimedia Commons",
                    "quarantine_path": "",
                    "reason": f"corrupted_image:{exc}",
                }
            )
            continue

        reject_reason = WIKIMEDIA_EXCLUSIONS.get(fname)
        if not reject_reason:
            if min(info.width, info.height) < 320:
                reject_reason = f"low_resolution_{info.width}x{info.height}"
            elif qc["laplacian_var"] < 20.0:
                reject_reason = f"severe_blur_laplacian_{qc['laplacian_var']}"
            elif qc["frac_near_white"] > 0.60:
                reject_reason = f"severe_overexposure_{qc['frac_near_white']}"
            elif qc["center_std"] < 6.0 and qc["edge_density"] < 0.005:
                reject_reason = "severe_occlusion_or_blank_frame"

        if reject_reason:
            qc_stats_by_source["wikimedia"]["qc_rejected"] += 1
            q_dest = quarantine_dir / fname
            shutil.copy2(src_path, q_dest)
            quarantine_rows.append(
                {
                    "image_id": img_id,
                    "file_name": fname,
                    "dataset_source": "Wikimedia Commons",
                    "quarantine_path": str(q_dest.relative_to(root)),
                    "reason": reject_reason,
                }
            )
            continue

        lic_terms = _wikimedia_license_terms(meta["license_short"], meta.get("license_url", ""))
        lic_terms["author_name"] = meta.get("artist") or "Wikimedia Commons contributor"
        lic_terms["attribution_status"] = "verified_wikimedia_commons_api_sha1"

        candidates.append(
            {
                "image_id": img_id,
                "file_name": fname,
                "stage_path": src_path,
                "dataset_source": "Wikimedia Commons",
                "source_label": "Wikimedia Commons (SHA-1 & license verified via Commons API)",
                "source_split": "unsplit_archive",
                "original_split": None,
                "source_archive": "images.zip",
                "source_archive_path": fname,
                "source_url": meta.get("image_url", ""),
                "description_url": meta.get("description_url", ""),
                "video_or_series_group": _wikimedia_series_group(fname, meta.get("title", "")),
                "info": info,
                "qc": qc,
                "license": lic_terms,
            }
        )

    # 3. Exact SHA-256 and pHash deduplication across the combined pool
    accepted_clean: list[dict[str, Any]] = []
    seen_sha: dict[str, str] = {}
    duplicate_rows: list[dict[str, Any]] = []

    for item in candidates:
        sha = item["info"].sha256
        ph = item["info"].phash
        src_key = "bdd100k" if item["dataset_source"] == "BDD100K" else "wikimedia"

        if sha in seen_sha:
            qc_stats_by_source[src_key]["dup_rejected"] += 1
            q_dest = quarantine_dir / item["file_name"]
            shutil.copy2(item["stage_path"], q_dest)
            quarantine_rows.append(
                {
                    "image_id": item["image_id"],
                    "file_name": item["file_name"],
                    "dataset_source": item["dataset_source"],
                    "quarantine_path": str(q_dest.relative_to(root)),
                    "reason": f"exact_sha256_duplicate_of_{seen_sha[sha]}",
                }
            )
            duplicate_rows.append(
                {
                    "check_type": "exact_sha256",
                    "image_id_1": seen_sha[sha],
                    "split_1": "accepted_pool",
                    "image_id_2": item["image_id"],
                    "split_2": "quarantined",
                    "sha256_match": True,
                    "phash_1": "",
                    "phash_2": ph,
                    "hamming_distance": 0,
                    "threshold": phash_threshold,
                    "status": "duplicate_detected",
                    "action": "quarantined",
                }
            )
            continue

        near_hit = None
        for existing in accepted_clean:
            dist = phash_hamming_distance(existing["info"].phash, ph)
            if dist <= phash_threshold:
                near_hit = (existing, dist)
                break

        if near_hit is not None:
            existing, dist = near_hit
            qc_stats_by_source[src_key]["dup_rejected"] += 1
            q_dest = quarantine_dir / item["file_name"]
            shutil.copy2(item["stage_path"], q_dest)
            quarantine_rows.append(
                {
                    "image_id": item["image_id"],
                    "file_name": item["file_name"],
                    "dataset_source": item["dataset_source"],
                    "quarantine_path": str(q_dest.relative_to(root)),
                    "reason": f"near_phash_duplicate_of_{existing['image_id']}_dist_{dist}",
                }
            )
            duplicate_rows.append(
                {
                    "check_type": "near_phash",
                    "image_id_1": existing["image_id"],
                    "split_1": "accepted_pool",
                    "image_id_2": item["image_id"],
                    "split_2": "quarantined",
                    "sha256_match": False,
                    "phash_1": existing["info"].phash,
                    "phash_2": ph,
                    "hamming_distance": dist,
                    "threshold": phash_threshold,
                    "status": "near_duplicate_detected",
                    "action": "quarantined",
                }
            )
            continue

        seen_sha[sha] = item["image_id"]
        qc_stats_by_source[src_key]["eligible"] += 1
        accepted_clean.append(item)

    # 4. Deterministic selection & split (Target 200: 40 dev / 160 cand, seed=82,
    #    preserving BDD100K original split and preventing same video/series across splits).
    bdd_dev = [x for x in accepted_clean if x["dataset_source"] == "BDD100K" and x["original_split"] == "development"]
    bdd_cand = [x for x in accepted_clean if x["dataset_source"] == "BDD100K" and x["original_split"] == "candidate"]
    wiki_pool = [x for x in accepted_clean if x["dataset_source"] == "Wikimedia Commons"]

    # Group Wikimedia images by series_group so burst shots never straddle dev/cand.
    wiki_groups_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in wiki_pool:
        wiki_groups_map[item["video_or_series_group"]].append(item)

    sorted_group_keys = sorted(wiki_groups_map.keys())
    rng = random.Random(seed)
    rng.shuffle(sorted_group_keys)

    dev_needed_from_wiki = max(0, 40 - len(bdd_dev))
    cand_needed_from_wiki = max(0, 160 - len(bdd_cand))

    wiki_dev: list[dict[str, Any]] = []
    wiki_cand: list[dict[str, Any]] = []
    wiki_surplus: list[dict[str, Any]] = []

    for gkey in sorted_group_keys:
        g_items = sorted(wiki_groups_map[gkey], key=lambda x: x["image_id"])
        if len(wiki_dev) + len(g_items) <= dev_needed_from_wiki:
            wiki_dev.extend(g_items)
        elif len(wiki_cand) + len(g_items) <= cand_needed_from_wiki:
            wiki_cand.extend(g_items)
        else:
            # Handle partial group only into surplus quarantine if needed, or fill exact target if singletons remain.
            if len(g_items) == 1 and len(wiki_dev) < dev_needed_from_wiki:
                wiki_dev.extend(g_items)
            elif len(g_items) == 1 and len(wiki_cand) < cand_needed_from_wiki:
                wiki_cand.extend(g_items)
            else:
                wiki_surplus.extend(g_items)

    for item in wiki_surplus:
        q_dest = quarantine_dir / item["file_name"]
        shutil.copy2(item["stage_path"], q_dest)
        quarantine_rows.append(
            {
                "image_id": item["image_id"],
                "file_name": item["file_name"],
                "dataset_source": item["dataset_source"],
                "quarantine_path": str(q_dest.relative_to(root)),
                "reason": "surplus_above_200_target_or_group_cap",
            }
        )

    final_dev = bdd_dev + wiki_dev
    final_cand = bdd_cand + wiki_cand
    # Deterministic order within each split using seed=82
    final_dev = sorted(final_dev, key=lambda x: x["image_id"])
    final_cand = sorted(final_cand, key=lambda x: x["image_id"])
    rng_dev = random.Random(seed)
    rng_dev.shuffle(final_dev)
    rng_cand = random.Random(seed + 1)
    rng_cand.shuffle(final_cand)

    for item in final_dev:
        item["split"] = "development"
    for item in final_cand:
        item["split"] = "candidate"

    final_all = final_dev + final_cand

    # Audit minimum intra-split and cross-split pHash distances
    min_cross_pair = None
    for i in range(len(final_all)):
        for j in range(i + 1, len(final_all)):
            a, b = final_all[i], final_all[j]
            dist = phash_hamming_distance(a["info"].phash, b["info"].phash)
            if a["split"] != b["split"]:
                if min_cross_pair is None or dist < min_cross_pair[0]:
                    min_cross_pair = (dist, a, b)

    if min_cross_pair is not None:
        dist, a, b = min_cross_pair
        duplicate_rows.append(
            {
                "check_type": "min_cross_split_distance",
                "image_id_1": a["image_id"],
                "split_1": a["split"],
                "image_id_2": b["image_id"],
                "split_2": b["split"],
                "sha256_match": False,
                "phash_1": a["info"].phash,
                "phash_2": b["info"].phash,
                "hamming_distance": dist,
                "threshold": phash_threshold,
                "status": "clean_no_leakage" if dist > phash_threshold else "leakage_detected",
                "action": "retained",
            }
        )

    # 5. Generate QC report and pre-activation development contact sheets
    qc_dir = root / "results" / "qc_phase32"
    qc_sheets_dir = qc_dir / "contact_sheets"
    qc_sheets_dir.mkdir(parents=True, exist_ok=True)
    dev_sheet_paths: list[str] = []
    for p_idx in range(0, len(final_dev), 12):
        page_num = (p_idx // 12) + 1
        chunk = final_dev[p_idx : p_idx + 12]
        items = [
            {
                "abs_path": it["stage_path"],
                "label_1": f"#{p_idx + k + 1} | {it['image_id']}",
                "label_2": f"{it['dataset_source']} | {it['info'].width}x{it['info'].height}",
            }
            for k, it in enumerate(chunk)
        ]
        out_png = qc_sheets_dir / f"dev_phase32_page_{page_num}.png"
        _render_contact_sheet(
            items=items,
            out_path=out_png,
            title=f"Phase 3.2 New Development Contact Sheet (Page {page_num}/{(len(final_dev) + 11) // 12})",
            subtitle=f"{len(final_dev)} development images (BDD100K={len(bdd_dev)}, Wikimedia={len(wiki_dev)}, seed={seed})",
            cols=4,
            rows=3,
        )
        dev_sheet_paths.append(str(out_png.relative_to(root)))

    qc_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "sources": qc_stats_by_source,
        "quarantined_total": len(quarantine_rows),
        "final_counts": {
            "total": len(final_all),
            "development": len(final_dev),
            "candidate": len(final_cand),
            "bdd100k_development": len(bdd_dev),
            "bdd100k_candidate": len(bdd_cand),
            "wikimedia_development": len(wiki_dev),
            "wikimedia_candidate": len(wiki_cand),
        },
        "min_cross_split_phash_distance": min_cross_pair[0] if min_cross_pair else None,
        "cross_split_video_or_series_overlap": len(
            {x["video_or_series_group"] for x in final_dev} & {x["video_or_series_group"] for x in final_cand}
        ),
        "development_contact_sheets": dev_sheet_paths,
    }
    (qc_dir / "qc_report.json").write_text(json.dumps(qc_report, indent=2, ensure_ascii=False), encoding="utf-8")

    if not activate:
        return qc_report

    # Replace active dataset directories cleanly (old COCO already backed up in backups/coco_v1/).
    dev_dir = root / "data" / "development" / "images"
    cand_dir = root / "data" / "candidate" / "images"
    hold_dir = root / "data" / "hold" / "images"
    priv_dir = root / "evaluation" / "private"
    _clear_dir(dev_dir)
    _clear_dir(cand_dir)
    _clear_dir(hold_dir)
    _clear_dir(priv_dir)

    retrieval_ts = datetime.now(timezone.utc).isoformat()
    manifest_rows: list[dict[str, Any]] = []
    sources_rows: list[dict[str, Any]] = []
    licenses_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []

    for rank_idx, item in enumerate(final_all, start=1):
        target_dir = dev_dir if item["split"] == "development" else cand_dir
        dest_file = target_dir / item["file_name"]
        shutil.copy2(item["stage_path"], dest_file)
        rel_path = str(dest_file.relative_to(root))
        info = item["info"]
        lic = item["license"]

        manifest_rows.append(
            {
                "image_id": item["image_id"],
                "file_name": item["file_name"],
                "relative_path": rel_path,
                "split": item["split"],
                "source": item["source_label"],
                "source_url": item["source_url"],
                "width": info.width,
                "height": info.height,
                "file_size_bytes": info.file_size_bytes,
                "sha256": info.sha256,
                "phash": info.phash,
                "license_id": lic["license_id"],
                "license_short": lic["license_short"],
                "license_url": lic["license_url"],
                "author_name": lic["author_name"],
            }
        )
        sources_rows.append(
            {
                "image_id": item["image_id"],
                "file_name": item["file_name"],
                "split": item["split"],
                "dataset_source": item["dataset_source"],
                "source_split": item["source_split"],
                "source_archive": item["source_archive"],
                "source_archive_path": item["source_archive_path"],
                "source_url": item["source_url"],
                "description_url": item["description_url"],
                "video_or_series_group": item["video_or_series_group"],
                "retrieval_timestamp_utc": retrieval_ts,
            }
        )
        licenses_rows.append(
            {
                "image_id": item["image_id"],
                "file_name": item["file_name"],
                "split": item["split"],
                "license_id": lic["license_id"],
                "license_name": lic["license_name"],
                "license_short": lic["license_short"],
                "license_url": lic["license_url"],
                "usage_terms": lic["usage_terms"],
                "attribution_required": lic["attribution_required"],
                "commercial_use_allowed": lic["commercial_use_allowed"],
                "derivatives_allowed": lic["derivatives_allowed"],
                "share_alike_required": lic["share_alike_required"],
                "author_name": lic["author_name"],
                "source_page_url": item["description_url"],
                "attribution_status": lic["attribution_status"],
            }
        )
        split_rows.append(
            {
                "image_id": item["image_id"],
                "file_name": item["file_name"],
                "split": item["split"],
                "relative_path": rel_path,
                "sha256": info.sha256,
                "phash": info.phash,
                "seed": seed,
                "selection_rank": rank_idx,
                "dataset_source": item["dataset_source"],
                "video_or_series_group": item["video_or_series_group"],
            }
        )

    meta_dir = root / "data" / "metadata"
    manifest_path = meta_dir / "manifest.csv"
    sources_path = meta_dir / "sources.csv"
    licenses_path = meta_dir / "licenses.csv"
    split_path = meta_dir / "split_manifest.csv"
    dup_path = meta_dir / "duplicate_report.csv"
    quar_path = meta_dir / "quarantine_manifest.csv"
    hold_path = meta_dir / "hold_manifest.csv"
    if hold_path.exists():
        hold_path.unlink()

    _write_csv(manifest_path, list(manifest_rows[0].keys()), manifest_rows)
    _write_csv(sources_path, list(sources_rows[0].keys()), sources_rows)
    _write_csv(licenses_path, list(licenses_rows[0].keys()), licenses_rows)
    _write_csv(split_path, list(split_rows[0].keys()), split_rows)
    _write_csv(
        dup_path,
        [
            "check_type",
            "image_id_1",
            "split_1",
            "image_id_2",
            "split_2",
            "sha256_match",
            "phash_1",
            "phash_2",
            "hamming_distance",
            "threshold",
            "status",
            "action",
        ],
        duplicate_rows,
    )
    _write_csv(
        quar_path,
        ["image_id", "file_name", "dataset_source", "quarantine_path", "reason"],
        quarantine_rows,
    )

    checksum_targets = [manifest_path, sources_path, licenses_path, split_path, dup_path, quar_path]
    checksum_lines = []
    manifest_checksums = {}
    for target in checksum_targets:
        rel = str(target.relative_to(root))
        digest = compute_sha256(target)
        manifest_checksums[rel] = digest
        checksum_lines.append(f"{digest}  {rel}\n")
    (meta_dir / "manifest.sha256").write_text("".join(checksum_lines), encoding="utf-8")

    # Reset development_review.csv cleanly for the 40 new development images (PENDING_USER_REVIEW).
    review_rows = []
    for order_idx, item in enumerate(final_dev, start=1):
        review_rows.append(
            {
                "review_order": order_idx,
                "image_id": item["image_id"],
                "file_name": item["file_name"],
                "relative_path": f"data/development/images/{item['file_name']}",
                "review_status": "PENDING_USER_REVIEW",
                "visual_person_present": "",
                "visual_car_present": "",
                "visual_person_next_to_car": "",
                "edge_case_type": "",
                "reviewer_notes": "",
            }
        )
    _write_csv(
        root / "evaluation" / "development_review.csv",
        list(review_rows[0].keys()),
        review_rows,
    )

    widths = [x["info"].width for x in final_all]
    heights = [x["info"].height for x in final_all]
    total_mb = round(sum(x["info"].file_size_bytes for x in final_all) / (1024 * 1024), 3)
    summary = {
        "project": "Day16-DriveSearch",
        "phase": 3.2,
        "generated_at_utc": retrieval_ts,
        "seed": seed,
        "sources": qc_stats_by_source,
        "actual_counts": {
            "total": len(final_all),
            "development": len(final_dev),
            "candidate": len(final_cand),
            "development_ratio": round(len(final_dev) / len(final_all), 4),
            "candidate_ratio": round(len(final_cand) / len(final_all), 4),
            "quarantined_count": len(quarantine_rows),
        },
        "selected_source_breakdown": dict(Counter(x["dataset_source"] for x in final_all)),
        "selected_license_distribution": dict(Counter(x["license"]["license_short"] for x in final_all)),
        "deduplication": {
            "phash_max_hamming_distance": phash_threshold,
            "exact_duplicates_rejected": sum(v["dup_rejected"] for v in qc_stats_by_source.values()),
            "min_cross_split_hamming_distance": min_cross_pair[0] if min_cross_pair else None,
            "cross_split_video_or_series_overlap": qc_report["cross_split_video_or_series_overlap"],
        },
        "image_statistics": {
            "min_width": min(widths),
            "max_width": max(widths),
            "min_height": min(heights),
            "max_height": max(heights),
            "total_disk_size_mb": total_mb,
        },
        "manifest_checksums_sha256": manifest_checksums,
        "development_contact_sheets": dev_sheet_paths,
    }
    (root / "results" / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return {"qc_report": qc_report, "dataset_summary": summary}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3.2 dataset replacement & quality control.")
    parser.add_argument("--seed", type=int, default=82)
    parser.add_argument("--no-activate", action="store_true", help="Only run QC and contact sheets without activating.")
    args = parser.parse_args()

    out = run_phase32_replacement(seed=args.seed, activate=not args.no_activate)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
