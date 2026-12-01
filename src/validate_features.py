"""Phase 2 feature validation script for Day16-DriveSearch.

Verifies embedding shapes/dtypes, NaN/Inf absence, L2 norms, bounding box bounds,
YOLO class mappings, manifest/feature checksums, model provenance, and strict
anti-leakage isolation (zero references to evaluation/private/).
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.utils import compute_sha256, load_config, resolve_path

YOLO_COCO_TARGET_MAP = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def run_feature_validation(
    config_path: str | Path,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Validate all Phase 2 extracted features, checksums, and anti-leakage rules."""
    root = project_root or Path(__file__).resolve().parent.parent
    config = load_config(resolve_path(root, config_path))

    errors: list[str] = []

    manifest_path = resolve_path(root, config["paths"]["manifest_csv"])
    embeddings_path = resolve_path(root, config["paths"]["image_embeddings_npy"])
    index_path = resolve_path(root, config["paths"]["image_index_csv"])
    detections_path = resolve_path(root, config["paths"]["detections_json"])
    summary_path = resolve_path(root, config["paths"]["feature_summary_json"])
    model_info_path = resolve_path(root, config["paths"]["model_info_json"])

    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))
    with index_path.open("r", newline="", encoding="utf-8") as handle:
        index_rows = list(csv.DictReader(handle))

    embeddings = np.load(embeddings_path)
    detections_data = json.loads(detections_path.read_text(encoding="utf-8"))
    feature_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    model_info = json.loads(model_info_path.read_text(encoding="utf-8"))

    num_manifest = len(manifest_rows)
    expected_dim = int(config["features"]["clip"]["embedding_dim"])

    # 1. Embedding count, shape, dtype, NaN/Inf, and L2 norm
    shape_ok = embeddings.shape == (num_manifest, expected_dim)
    if not shape_ok:
        errors.append(f"Embedding shape mismatch: got {embeddings.shape}, expected ({num_manifest}, {expected_dim})")

    dtype_ok = embeddings.dtype == np.float32
    if not dtype_ok:
        errors.append(f"Embedding dtype mismatch: got {embeddings.dtype}, expected float32")

    has_nan = bool(np.isnan(embeddings).any())
    has_inf = bool(np.isinf(embeddings).any())
    if has_nan or has_inf:
        errors.append(f"Embeddings contain invalid values: has_nan={has_nan}, has_inf={has_inf}")

    norms = np.linalg.norm(embeddings, axis=1)
    min_norm = float(norms.min()) if len(norms) else 0.0
    max_norm = float(norms.max()) if len(norms) else 0.0
    l2_norm_ok = bool(np.allclose(norms, 1.0, atol=1e-4)) if len(norms) else False
    if not l2_norm_ok:
        errors.append(f"L2 norm check failed: min={min_norm:.6f}, max={max_norm:.6f}")

    # 2. Index alignment with manifest
    index_aligned = len(index_rows) == num_manifest
    if not index_aligned:
        errors.append(f"image_index.csv row count {len(index_rows)} != manifest {num_manifest}")
    else:
        for i, (m_row, i_row) in enumerate(zip(manifest_rows, index_rows)):
            if (
                int(i_row["embedding_index"]) != i
                or str(i_row["image_id"]) != str(m_row["image_id"])
                or i_row["sha256"] != m_row["sha256"]
                or i_row["split"] != m_row["split"]
            ):
                index_aligned = False
                errors.append(f"image_index.csv mismatch at row {i} (image_id={m_row['image_id']})")
                break

    # 3. YOLO detections, bounding boxes, and class mapping
    det_records = detections_data.get("records", [])
    det_count_ok = len(det_records) == num_manifest
    if not det_count_ok:
        errors.append(f"detections.json record count {len(det_records)} != manifest {num_manifest}")

    bbox_errors: list[str] = []
    class_errors: list[str] = []
    target_classes = set(config["features"]["yolo"]["target_classes"])
    total_boxes = 0

    for m_row, d_rec in zip(manifest_rows, det_records):
        if str(d_rec["image_id"]) != str(m_row["image_id"]) or d_rec["sha256"] != m_row["sha256"]:
            bbox_errors.append(f"Detection record alignment mismatch at image_id={m_row['image_id']}")
            continue
        w = float(d_rec["width"])
        h = float(d_rec["height"])
        for det in d_rec.get("detections", []):
            total_boxes += 1
            cid = int(det["class_id"])
            cname = det["class_name"]
            if cname not in target_classes or YOLO_COCO_TARGET_MAP.get(cid) != cname:
                class_errors.append(f"Invalid class mapping in image {d_rec['image_id']}: {cid}->{cname}")
            conf = float(det["confidence"])
            if not (0.0 <= conf <= 1.0):
                bbox_errors.append(f"Invalid confidence {conf} in image {d_rec['image_id']}")
            x1, y1, x2, y2 = [float(v) for v in det["bbox_xyxy"]]
            nx1, ny1, nx2, ny2 = [float(v) for v in det["bbox_xyxyn"]]
            if not (0.0 <= x1 < x2 <= w + 1e-3 and 0.0 <= y1 < y2 <= h + 1e-3):
                bbox_errors.append(f"Out-of-bounds xyxy {det['bbox_xyxy']} for {w}x{h}")
            if not (0.0 <= nx1 < nx2 <= 1.0 + 1e-5 and 0.0 <= ny1 < ny2 <= 1.0 + 1e-5):
                bbox_errors.append(f"Out-of-bounds xyxyn {det['bbox_xyxyn']}")
            if abs(nx1 - x1 / w) > 1e-3 or abs(ny1 - y1 / h) > 1e-3 or abs(nx2 - x2 / w) > 1e-3 or abs(ny2 - y2 / h) > 1e-3:
                bbox_errors.append(f"Normalized bbox mismatch in image {d_rec['image_id']}")

    errors.extend(class_errors[:10])
    errors.extend(bbox_errors[:10])

    # 4. Checksums & model provenance
    actual_manifest_sha = compute_sha256(manifest_path)
    actual_emb_sha = compute_sha256(embeddings_path)
    actual_idx_sha = compute_sha256(index_path)
    actual_det_sha = compute_sha256(detections_path)

    checksums_ok = (
        feature_summary.get("manifest_sha256") == actual_manifest_sha
        and feature_summary.get("clip", {}).get("embeddings_sha256") == actual_emb_sha
        and feature_summary.get("clip", {}).get("index_sha256") == actual_idx_sha
        and feature_summary.get("yolo", {}).get("detections_sha256") == actual_det_sha
    )
    if not checksums_ok:
        errors.append("Checksum mismatch between feature artifacts on disk and results/feature_summary.json")

    clip_meta = model_info.get("models", {}).get("clip", {})
    yolo_meta = model_info.get("models", {}).get("yolo", {})
    model_info_ok = all(
        [
            bool(clip_meta.get("source")),
            bool(clip_meta.get("library_version")),
            bool(clip_meta.get("license")),
            bool(clip_meta.get("pretrained_exposure_note")),
            bool(yolo_meta.get("source")),
            bool(yolo_meta.get("library_version")),
            bool(yolo_meta.get("license")),
            bool(yolo_meta.get("pretrained_exposure_note")),
        ]
    )
    if not model_info_ok:
        errors.append("results/model_info.json missing required source, version, license, or exposure disclosure")

    # 5. Anti-leakage AST check on Phase 2 extraction modules (ignores docstrings)
    import ast

    phase2_files = [
        root / "src" / "extract_clip.py",
        root / "src" / "extract_yolo.py",
        root / "src" / "build_index.py",
    ]
    forbidden_tokens = ["evaluation/private", "private_eval_dir", "captions_val2017", "instances_val2017"]
    leakage_hits: list[str] = []
    for pfile in phase2_files:
        tree = ast.parse(pfile.read_text(encoding="utf-8"))
        docstring_nodes = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    docstring_nodes.add(id(first.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_nodes:
                for tok in forbidden_tokens:
                    if tok in node.value:
                        leakage_hits.append(f"{pfile.name}:{tok}")
    if leakage_hits:
        errors.append(f"Forbidden private-data references found in Phase 2 modules: {leakage_hits}")

    report = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": len(errors) == 0,
        "checks": {
            "num_images": num_manifest,
            "embeddings_shape": list(embeddings.shape),
            "embeddings_dtype": str(embeddings.dtype),
            "has_nan": has_nan,
            "has_inf": has_inf,
            "l2_norm_min": round(min_norm, 6),
            "l2_norm_max": round(max_norm, 6),
            "l2_norm_valid": l2_norm_ok,
            "image_index_aligned": index_aligned,
            "detections_count_aligned": det_count_ok,
            "total_bounding_boxes_checked": total_boxes,
            "invalid_class_mappings": len(class_errors),
            "invalid_bounding_boxes": len(bbox_errors),
            "checksums_verified": checksums_ok,
            "model_provenance_complete": model_info_ok,
            "phase2_anti_leakage_clean": len(leakage_hits) == 0,
        },
        "errors": errors,
    }

    out_path = resolve_path(root, config["paths"]["feature_validation_json"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Phase 2 extracted features for Day16-DriveSearch.")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to experiment YAML config.")
    args = parser.parse_args()

    report = run_feature_validation(config_path=args.config)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
