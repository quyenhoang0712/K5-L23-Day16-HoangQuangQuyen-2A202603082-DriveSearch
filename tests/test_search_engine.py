"""Unit and integration tests for Day16-DriveSearch Phase 3 search engine."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from src.class_search import rank_class_search
from src.hybrid_search import rank_hybrid_search
from src.search_engine import run_search_pipeline
from src.semantic_search import rank_semantic_search, resolve_query_text
from src.spatial_search import compute_pair_spatial_metrics, rank_spatial_search, score_image_spatial
from src.validate_search import run_search_validation


def _synthetic_records() -> tuple[list[dict], np.ndarray, np.ndarray]:
    records = [
        # 1: side-by-side person & car (close, high vertical overlap)
        {
            "image_id": 1001,
            "file_name": "001001.jpg",
            "relative_path": "data/development/images/001001.jpg",
            "split": "development",
            "width": 640,
            "height": 480,
            "detections": [
                {"class_id": 0, "class_name": "person", "confidence": 0.90, "bbox_xyxy": [100, 150, 180, 350]},
                {"class_id": 2, "class_name": "car", "confidence": 0.92, "bbox_xyxy": [190, 180, 420, 350]},
            ],
        },
        # 2: multiple persons and multiple cars (one adjacent pair, others distant)
        {
            "image_id": 1002,
            "file_name": "001002.jpg",
            "relative_path": "data/development/images/001002.jpg",
            "split": "development",
            "width": 640,
            "height": 480,
            "detections": [
                {"class_id": 0, "class_name": "person", "confidence": 0.85, "bbox_xyxy": [10, 20, 40, 90]},
                {"class_id": 0, "class_name": "person", "confidence": 0.88, "bbox_xyxy": [310, 200, 370, 360]},
                {"class_id": 0, "class_name": "person", "confidence": 0.60, "bbox_xyxy": [580, 30, 620, 120]},
                {"class_id": 2, "class_name": "car", "confidence": 0.80, "bbox_xyxy": [50, 320, 180, 420]},
                {"class_id": 2, "class_name": "car", "confidence": 0.91, "bbox_xyxy": [375, 220, 560, 360]},
            ],
        },
        # 3: person only (no car)
        {
            "image_id": 1003,
            "file_name": "001003.jpg",
            "relative_path": "data/development/images/001003.jpg",
            "split": "development",
            "width": 640,
            "height": 480,
            "detections": [
                {"class_id": 0, "class_name": "person", "confidence": 0.95, "bbox_xyxy": [200, 120, 300, 400]},
            ],
        },
        # 4: car only (no person)
        {
            "image_id": 1004,
            "file_name": "001004.jpg",
            "relative_path": "data/development/images/001004.jpg",
            "split": "development",
            "width": 640,
            "height": 480,
            "detections": [
                {"class_id": 2, "class_name": "car", "confidence": 0.96, "bbox_xyxy": [100, 200, 400, 380]},
            ],
        },
        # 5: neither person nor car (bus only)
        {
            "image_id": 1005,
            "file_name": "001005.jpg",
            "relative_path": "data/development/images/001005.jpg",
            "split": "development",
            "width": 640,
            "height": 480,
            "detections": [
                {"class_id": 5, "class_name": "bus", "confidence": 0.89, "bbox_xyxy": [80, 100, 500, 380]},
            ],
        },
    ]

    rng = np.random.default_rng(82)
    img_embs = rng.normal(size=(5, 512)).astype(np.float32)
    img_embs /= np.linalg.norm(img_embs, axis=1, keepdims=True)
    txt_emb = img_embs[0:1].copy()
    return records, img_embs, txt_emb


def test_no_nan_inf_no_duplicate_ids_and_top_k() -> None:
    records, img_embs, txt_emb = _synthetic_records()
    for rows in (
        rank_class_search(records, seed=82),
        rank_semantic_search(records, img_embs, txt_emb, seed=82),
        rank_spatial_search(records, seed=82),
        rank_hybrid_search(records, img_embs, txt_emb, seed=82),
    ):
        ids = [r["image_id"] for r in rows]
        assert len(ids) == len(set(ids)) == len(records)
        assert [r["rank"] for r in rows] == list(range(1, len(records) + 1))
        assert all(math.isfinite(float(r["score"])) for r in rows)
        assert len(rows[:3]) == 3


def test_reproducibility_seed_82() -> None:
    records, img_embs, txt_emb = _synthetic_records()
    assert rank_class_search(records, seed=82) == rank_class_search(records, seed=82)
    assert rank_semantic_search(records, img_embs, txt_emb, seed=82) == rank_semantic_search(records, img_embs, txt_emb, seed=82)
    assert rank_spatial_search(records, seed=82) == rank_spatial_search(records, seed=82)
    assert rank_hybrid_search(records, img_embs, txt_emb, seed=82) == rank_hybrid_search(records, img_embs, txt_emb, seed=82)


def test_missing_person_or_car_and_hybrid_fallback() -> None:
    records, img_embs, txt_emb = _synthetic_records()
    v1 = {r["image_id"]: r for r in rank_class_search(records, seed=82)}
    v3 = {r["image_id"]: r for r in rank_spatial_search(records, seed=82)}
    v4 = {r["image_id"]: r for r in rank_hybrid_search(records, img_embs, txt_emb, seed=82)}

    assert v1["1003"]["tier"] == 1 and v1["1004"]["tier"] == 1 and v1["1005"]["tier"] == 0
    assert v3["1003"]["has_person_car_pair"] is False and v3["1003"]["score"] == 0.0
    assert v3["1004"]["has_person_car_pair"] is False and v3["1004"]["score"] == 0.0
    assert v3["1005"]["has_person_car_pair"] is False and v3["1005"]["score"] == 0.0

    assert v4["1001"]["yolo_fallback_mode"] == "full_pair"
    assert v4["1003"]["yolo_fallback_mode"] == "single_class_partial"
    assert v4["1005"]["yolo_fallback_mode"] == "no_yolo_target_clip_only"


def test_multi_person_multi_car_and_spatial_coordinates() -> None:
    records, _, _ = _synthetic_records()
    multi = records[1]  # 3 persons x 2 cars = 6 pairs
    sp = score_image_spatial(multi)
    assert sp["has_person_car_pair"] is True
    assert sp["person_count"] == 3
    assert sp["car_count"] == 2
    assert sp["num_pairs_evaluated"] == 6
    assert 0.0 <= sp["spatial_score"] <= 1.0
    assert 0.0 <= sp["vertical_overlap_ratio"] <= 1.0
    assert sp["physical_distance_inferred"] is False

    # Side-by-side pair should outscore vertically stacked pair with identical edge gap.
    side_by_side = compute_pair_spatial_metrics([100, 200, 160, 360], [170, 220, 360, 360])
    stacked = compute_pair_spatial_metrics([200, 40, 260, 200], [170, 210, 360, 350])
    assert side_by_side["vertical_overlap_ratio"] > stacked["vertical_overlap_ratio"]
    assert side_by_side["spatial_score"] > stacked["spatial_score"]


def test_vietnamese_query_explicit_mapping() -> None:
    vi_map = {"Người ở cạnh ô tô": "A person next to a car"}
    res_vi = resolve_query_text("Người ở cạnh ô tô", vi_map)
    res_en = resolve_query_text("A person next to a car", vi_map)
    assert res_vi["was_mapped_from_vi"] is True
    assert res_vi["resolved_english_query"] == "A person next to a car"
    assert res_en["was_mapped_from_vi"] is False
    assert res_vi["resolved_english_query"] == res_en["resolved_english_query"]


def test_candidate_blocked_and_anti_leakage() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    with pytest.raises(PermissionError):
        run_search_pipeline(
            config_path="configs/search.yaml",
            project_root=repo_root,
            split="candidate",
            confirm_params_locked=False,
        )

    forbidden = [
        "evaluation/private",
        "candidate_annotations",
        "development_annotations",
        "instances_val2017",
        "captions_val2017",
    ]
    for rel in (
        "src/class_search.py",
        "src/semantic_search.py",
        "src/spatial_search.py",
        "src/hybrid_search.py",
        "src/search_engine.py",
        "src/validate_search.py",
    ):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
        doc_ids = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    doc_ids.add(id(first.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
                for tok in forbidden:
                    if rel == "src/validate_search.py" and tok in forbidden:
                        continue
                    assert tok not in node.value, f"Forbidden token {tok!r} in {rel}"


def test_real_development_search_passes_validation_if_present() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    dev_v1 = repo_root / "results" / "development" / "ranking_v1.csv"
    if not dev_v1.is_file():
        pytest.skip("Development search rankings not yet generated.")

    report = run_search_validation(config_path="configs/search.yaml", project_root=repo_root)
    assert report["passed"] is True, f"Search validation failed: {report['errors']}"
    assert report["development_count"] == 40
    assert report["vi_to_en_mapping_verified"] is True
    assert report["reproducibility_verified"] is True
    assert report["development_review_verified"] is True
    assert report["anti_leakage_clean"] is True
    assert report["premature_candidate_files"] == []
