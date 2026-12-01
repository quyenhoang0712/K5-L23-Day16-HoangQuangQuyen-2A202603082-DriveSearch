"""Unit and integration tests for Day16-DriveSearch Phase 1 dataset pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml
from PIL import Image, ImageDraw

from src.download_dataset import run_download_pipeline, select_eligible_pool
from src.utils import PROHIBITED_PUBLIC_COLUMNS, verify_and_hash_image
from src.validate_dataset import run_validation


def _make_synthetic_image(path: Path, color: tuple[int, int, int], pattern: str = "rect") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), color=color)
    draw = ImageDraw.Draw(img)
    if pattern == "rect":
        draw.rectangle([8, 8, 56, 56], fill=(255 - color[0], color[1], 128))
    elif pattern == "diag":
        draw.line([0, 0, 63, 63], fill=(255, 255, 255), width=4)
        draw.ellipse([16, 16, 48, 48], fill=(10, 200, 30))
    elif pattern == "stripes":
        for x in range(0, 64, 8):
            draw.line([x, 0, x, 63], fill=(240, 240, 240), width=2)
    img.save(path, format="JPEG", quality=95)


def test_select_eligible_pool_deterministic_and_license_filtered() -> None:
    instances = {
        "licenses": [
            {"id": 4, "name": "Attribution License", "url": "http://creativecommons.org/licenses/by/2.0/"},
            {"id": 5, "name": "Attribution-ShareAlike License", "url": "http://creativecommons.org/licenses/by-sa/2.0/"},
            {"id": 7, "name": "No known copyright restrictions", "url": "http://flickr.com/commons/usage/"},
        ],
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 3, "name": "car"},
            {"id": 6, "name": "bus"},
        ],
        "images": [
            {"id": 10, "file_name": "000010.jpg", "license": 4, "width": 64, "height": 64},
            {"id": 20, "file_name": "000020.jpg", "license": 5, "width": 64, "height": 64},
            {"id": 30, "file_name": "000030.jpg", "license": 7, "width": 64, "height": 64},  # excluded license
            {"id": 40, "file_name": "000040.jpg", "license": None, "width": 64, "height": 64},  # unknown license
            {"id": 50, "file_name": "000050.jpg", "license": 4, "width": 64, "height": 64},  # non-traffic (person only)
            {"id": 60, "file_name": "000060.jpg", "license": 4, "width": 64, "height": 64},
        ],
        "annotations": [
            {"id": 1, "image_id": 10, "category_id": 3},
            {"id": 2, "image_id": 20, "category_id": 6},
            {"id": 3, "image_id": 30, "category_id": 3},
            {"id": 4, "image_id": 40, "category_id": 3},
            {"id": 5, "image_id": 50, "category_id": 1},
            {"id": 6, "image_id": 60, "category_id": 3},
        ],
    }

    pool_a, stats_a = select_eligible_pool(
        instances_data=instances,
        traffic_categories=["car", "truck", "bus", "motorcycle", "bicycle"],
        preferred_license_ids=[4, 5],
        excluded_license_ids=[7],
        strict_preferred_only=True,
        seed=82,
    )
    pool_b, _ = select_eligible_pool(
        instances_data=instances,
        traffic_categories=["car", "truck", "bus", "motorcycle", "bicycle"],
        preferred_license_ids=[4, 5],
        excluded_license_ids=[7],
        strict_preferred_only=True,
        seed=82,
    )

    assert [x["id"] for x in pool_a] == [x["id"] for x in pool_b]
    assert set(x["id"] for x in pool_a) == {10, 20, 60}
    assert stats_a["license_excluded_count"] == 2
    assert stats_a["total_traffic_images"] == 5


def test_verify_and_hash_image_rejects_corrupted_jpeg(tmp_path: Path) -> None:
    valid_path = tmp_path / "valid.jpg"
    _make_synthetic_image(valid_path, (40, 120, 200))
    info = verify_and_hash_image(valid_path, expected_width=64, expected_height=64)
    assert info.width == 64
    assert info.height == 64
    assert len(info.sha256) == 64

    corrupted_path = tmp_path / "corrupted.jpg"
    corrupted_path.write_bytes(valid_path.read_bytes()[:30])
    with pytest.raises(Exception):
        verify_and_hash_image(corrupted_path)


def test_pipeline_deduplicates_and_isolates_splits(tmp_path: Path) -> None:
    cache_ann_dir = tmp_path / "data" / "cache" / "annotations"
    cache_img_dir = tmp_path / "data" / "cache" / "images"
    cache_ann_dir.mkdir(parents=True, exist_ok=True)
    cache_img_dir.mkdir(parents=True, exist_ok=True)

    # Create 5 distinct patterns + 1 exact duplicate + 1 near-duplicate
    specs = [
        (101, "000101.jpg", (20, 40, 80), "rect"),
        (102, "000102.jpg", (200, 30, 50), "diag"),
        (103, "000103.jpg", (10, 180, 220), "stripes"),
        (104, "000104.jpg", (240, 200, 10), "rect"),
        (105, "000105.jpg", (80, 20, 190), "diag"),
        (106, "000106.jpg", (20, 40, 80), "rect"),  # exact duplicate of 101
    ]
    for _, fname, color, pat in specs:
        _make_synthetic_image(cache_img_dir / fname, color, pat)

    images_meta = []
    anns_meta = []
    caps_meta = []
    for idx, (img_id, fname, _, _) in enumerate(specs, start=1):
        images_meta.append(
            {
                "id": img_id,
                "file_name": fname,
                "license": 4 if idx % 2 else 5,
                "width": 64,
                "height": 64,
                "coco_url": f"http://example.com/{fname}",
                "flickr_url": f"http://farm1.staticflickr.com/1/{1000 + img_id}_abc_z.jpg",
                "date_captured": "2017-01-01 00:00:00",
            }
        )
        anns_meta.append({"id": idx, "image_id": img_id, "category_id": 3, "bbox": [0, 0, 10, 10]})
        caps_meta.append({"id": idx, "image_id": img_id, "caption": f"Secret ground truth caption {img_id}"})

    instances_payload = {
        "info": {"description": "Synthetic test"},
        "licenses": [
            {"id": 4, "name": "Attribution License", "url": "http://creativecommons.org/licenses/by/2.0/"},
            {"id": 5, "name": "Attribution-ShareAlike License", "url": "http://creativecommons.org/licenses/by-sa/2.0/"},
        ],
        "categories": [{"id": 3, "name": "car"}],
        "images": images_meta,
        "annotations": anns_meta,
    }
    captions_payload = {"annotations": caps_meta}

    (cache_ann_dir / "instances_val2017.json").write_text(json.dumps(instances_payload), encoding="utf-8")
    (cache_ann_dir / "captions_val2017.json").write_text(json.dumps(captions_payload), encoding="utf-8")
    (tmp_path / ".gitignore").write_text(
        "data/development/images/*\ndata/candidate/images/*\ndata/hold/images/*\nevaluation/private/*\nbackups/\n*.zip\n",
        encoding="utf-8",
    )

    cfg = {
        "project": {"name": "Day16-DriveSearch", "phase": 1.1},
        "dataset": {
            "source_name": "COCO",
            "source_version": "2017",
            "coco_split": "val2017",
            "annotations_url": "http://example.com/unused.zip",
            "instances_member": "annotations/instances_val2017.json",
            "captions_member": "annotations/captions_val2017.json",
            "target_total_images": 4,
            "allow_below_target_total": True,
            "split_ratio_development": 0.25,
            "splits": {"development": 1, "candidate": 3},
            "seed": 82,
            "traffic_categories": ["car", "truck", "bus", "motorcycle", "bicycle"],
            "prohibited_sampling_filters": ["person_next_to_car"],
        },
        "licensing": {
            "preferred_license_ids": [4, 5],
            "strict_preferred_only": True,
            "excluded_license_ids": [7],
            "allowed_license_prefixes": ["CC BY"],
            "fetch_flickr_attribution": False,
            "require_verified_attribution": False,
            "flickr_oembed_url": "https://www.flickr.com/services/oembed/",
        },
        "deduplication": {
            "check_sha256": True,
            "check_phash": True,
            "phash_hash_size": 8,
            "phash_max_hamming_distance": 6,
            "audit_near_pair_threshold": 10,
        },
        "download": {
            "max_workers": 2,
            "request_timeout_seconds": 5,
            "max_retries": 1,
            "backoff_factor": 0.1,
            "batch_buffer_size": 4,
            "use_cache": True,
            "verify_dimensions_match_coco": True,
        },
        "paths": {
            "cache_dir": "data/cache",
            "development_images_dir": "data/development/images",
            "candidate_images_dir": "data/candidate/images",
            "metadata_dir": "data/metadata",
            "private_eval_dir": "evaluation/private",
            "results_dir": "results",
            "manifest_csv": "data/metadata/manifest.csv",
            "sources_csv": "data/metadata/sources.csv",
            "licenses_csv": "data/metadata/licenses.csv",
            "split_manifest_csv": "data/metadata/split_manifest.csv",
            "duplicate_report_csv": "data/metadata/duplicate_report.csv",
            "dataset_summary_json": "results/dataset_summary.json",
            "validation_report_json": "results/validation_report.json",
        },
    }
    cfg_path = tmp_path / "configs" / "experiment.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    summary = run_download_pipeline(config_path=cfg_path, project_root=tmp_path, skip_flickr_lookup=True)
    assert summary["actual_counts"]["total"] == 4
    assert summary["actual_counts"]["development"] == 1
    assert summary["actual_counts"]["candidate"] == 3

    report = run_validation(config_path=cfg_path, project_root=tmp_path)
    assert report["passed"] is True, report["errors"]
    assert report["checks"]["reproducibility_seed_82"] == "passed"

    # Verify no ground-truth column leaked into public manifest
    with (tmp_path / "data" / "metadata" / "manifest.csv").open("r", encoding="utf-8") as h:
        header = csv.DictReader(h).fieldnames or []
    assert not any(col.lower() in PROHIBITED_PUBLIC_COLUMNS for col in header)


def test_real_dataset_passes_validation_if_present() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    manifest = repo_root / "data" / "metadata" / "manifest.csv"
    if not manifest.is_file():
        pytest.skip("Real dataset not yet downloaded in workspace.")

    report = run_validation(config_path="configs/experiment.yaml", project_root=repo_root)
    assert report["passed"] is True, f"Validation failed: {report['errors']}"
    assert report["counts"]["actual_total"] == 200
    assert report["counts"]["actual_development"] == 40
    assert report["counts"]["actual_candidate"] == 160
    assert report["checks"]["unverified_active_images_count"] == 0
    assert report["checks"]["cross_split_video_or_series_overlap"] == 0
    assert report["checks"]["manifest_checksums_verified"] is True
    assert report["checks"]["reproducibility_seed_82"] == "passed"
