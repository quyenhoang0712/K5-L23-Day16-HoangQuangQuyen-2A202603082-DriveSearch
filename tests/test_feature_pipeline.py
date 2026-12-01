"""Unit and integration tests for Day16-DriveSearch Phase 2 feature extraction."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.extract_clip import (
    cosine_similarity,
    encode_text_queries,
    l2_normalize,
    select_torch_device,
)
from src.validate_features import run_feature_validation


def test_l2_normalize_and_cosine_similarity() -> None:
    vecs = np.array([[3.0, 4.0, 0.0], [0.0, 5.0, 12.0]], dtype=np.float32)
    normed = l2_normalize(vecs)
    assert normed.dtype == np.float32
    assert np.allclose(np.linalg.norm(normed, axis=1), 1.0, atol=1e-6)

    sim = cosine_similarity(normed, normed)
    assert sim.shape == (2, 2)
    assert np.allclose(np.diag(sim), 1.0, atol=1e-6)
    assert np.all(sim >= -1.0001) and np.all(sim <= 1.0001)


def test_select_torch_device_fallback() -> None:
    dev_cpu, mode_cpu = select_torch_device(prefer_mps=False, fallback_to_cpu=True)
    assert dev_cpu == "cpu"
    assert mode_cpu == "cpu"

    dev_auto, _ = select_torch_device(prefer_mps=True, fallback_to_cpu=True)
    assert dev_auto in {"mps", "cpu"}


def test_phase2_anti_leakage_data_boundaries() -> None:
    import ast

    repo_root = Path(__file__).resolve().parent.parent
    forbidden = ["evaluation/private", "private_eval_dir", "captions_val2017", "instances_val2017", "person_next_to_car"]
    for rel in (
        "src/extract_clip.py",
        "src/extract_yolo.py",
        "src/build_index.py",
    ):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
        docstring_nodes = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    docstring_nodes.add(id(first.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_nodes:
                for tok in forbidden:
                    assert tok not in node.value, f"Forbidden token {tok!r} found in executable code of {rel}"


def test_real_features_pass_validation_if_present() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    emb_path = repo_root / "features" / "image_embeddings.npy"
    if not emb_path.is_file():
        pytest.skip("Phase 2 features not yet generated in workspace.")

    with (repo_root / "data" / "metadata" / "manifest.csv").open("r", encoding="utf-8") as h:
        manifest_count = sum(1 for _ in csv.DictReader(h))

    report = run_feature_validation(config_path="configs/experiment.yaml", project_root=repo_root)
    assert report["passed"] is True, f"Feature validation failed: {report['errors']}"
    assert report["checks"]["num_images"] == manifest_count
    assert report["checks"]["embeddings_shape"] == [manifest_count, 512]
    assert report["checks"]["embeddings_dtype"] == "float32"
    assert report["checks"]["has_nan"] is False
    assert report["checks"]["has_inf"] is False
    assert report["checks"]["l2_norm_valid"] is True
    assert report["checks"]["image_index_aligned"] is True
    assert report["checks"]["detections_count_aligned"] is True
    assert report["checks"]["invalid_class_mappings"] == 0
    assert report["checks"]["invalid_bounding_boxes"] == 0
    assert report["checks"]["checksums_verified"] is True
    assert report["checks"]["model_provenance_complete"] is True
    assert report["checks"]["phase2_anti_leakage_clean"] is True


def test_clip_text_embedding_and_cosine_contract_if_present() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    emb_path = repo_root / "features" / "image_embeddings.npy"
    if not emb_path.is_file():
        pytest.skip("Phase 2 features not yet generated in workspace.")

    with (repo_root / "features" / "image_index.csv").open(newline="", encoding="utf-8") as handle:
        dev_indices = [int(row["embedding_index"]) for row in csv.DictReader(handle) if row["split"] == "development"]
    image_embs = np.load(emb_path)[dev_indices]
    try:
        text_embs = encode_text_queries(
            ["a traffic intersection with cars and buses", "a motorcycle parked near a sidewalk"],
            model_name="ViT-B-32",
            pretrained="openai",
        )
    except Exception as exc:
        pytest.skip(f"Skipping offline text embedding test (weights unavailable offline): {exc}")

    assert text_embs.shape == (2, 512)
    assert text_embs.dtype == np.float32
    assert np.isfinite(text_embs).all()
    assert np.allclose(np.linalg.norm(text_embs, axis=1), 1.0, atol=1e-4)

    sim = cosine_similarity(image_embs, text_embs)
    assert sim.shape == (image_embs.shape[0], 2)
    assert np.isfinite(sim).all()
    assert np.all(sim >= -1.0001) and np.all(sim <= 1.0001)
