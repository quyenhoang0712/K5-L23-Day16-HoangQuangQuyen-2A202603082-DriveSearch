"""Phase 2 sequential feature extraction orchestrator for Day16-DriveSearch.

Verifies Phase 1.1 dataset checksums first, runs CLIP ViT-B/32 and YOLO11n
sequentially to conserve RAM on 8GB Apple M1, and writes model_info.json and
feature_summary.json without accessing evaluation/private/.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from src.extract_clip import run_clip_extraction
from src.extract_yolo import run_yolo_extraction
from src.utils import compute_sha256, load_config, resolve_path


def _verify_manifest_checksum(config: dict[str, Any], root: Path) -> str:
    manifest_path = resolve_path(root, config["paths"]["manifest_csv"])
    checksum_file = resolve_path(root, config["paths"].get("manifest_checksum_file", "data/metadata/manifest.sha256"))
    actual_manifest_sha = compute_sha256(manifest_path)

    if checksum_file.is_file():
        expected_map: dict[str, str] = {}
        for line in checksum_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                expected_map[parts[1].strip()] = parts[0]
        rel_manifest = str(manifest_path.relative_to(root))
        expected_sha = expected_map.get(rel_manifest)
        if expected_sha and expected_sha != actual_manifest_sha:
            raise RuntimeError(
                f"Manifest checksum mismatch! Expected {expected_sha}, got {actual_manifest_sha}. "
                "Re-run Phase 1.1 validation before feature extraction."
            )
    return actual_manifest_sha


def run_build_index(
    config_path: str | Path,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Run Phase 2 CLIP + YOLO extraction sequentially and record summaries."""
    root = project_root or Path(__file__).resolve().parent.parent
    config = load_config(resolve_path(root, config_path))

    manifest_sha256 = _verify_manifest_checksum(config, root)

    # Sequential execution: CLIP first, free RAM, then YOLO11n.
    clip_summary = run_clip_extraction(config_path=config_path, project_root=root)
    gc.collect()
    yolo_summary = run_yolo_extraction(config_path=config_path, project_root=root)
    gc.collect()

    generated_at = datetime.now(timezone.utc).isoformat()

    model_info = {
        "generated_at_utc": generated_at,
        "runtime_environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        },
        "models": {
            "clip": {
                "role": "Global semantic image & text embedding",
                "model_name": clip_summary["model_name"],
                "pretrained": clip_summary["pretrained"],
                "library": clip_summary["library"],
                "library_version": clip_summary["library_version"],
                "license": clip_summary["license"],
                "source": clip_summary["source"],
                "embedding_dim": clip_summary["embedding_dim"],
                "normalization": "L2 unit norm (float32)",
                "similarity_metric": "cosine_similarity",
                "device_used": clip_summary["device_used"],
                "pretrained_exposure_note": clip_summary["pretrained_exposure_note"],
            },
            "yolo": {
                "role": "Traffic object detection (person + vehicles)",
                "model_name": yolo_summary["model_name"],
                "library": yolo_summary["library"],
                "library_version": yolo_summary["library_version"],
                "license": yolo_summary["license"],
                "source": yolo_summary["source"],
                "target_class_mapping": yolo_summary["target_class_mapping"],
                "conf_threshold": yolo_summary["conf_threshold"],
                "iou_threshold": yolo_summary["iou_threshold"],
                "device_used": yolo_summary["device_used"],
                "pretrained_exposure_note": yolo_summary["pretrained_exposure_note"],
            },
        },
        "anti_leakage_disclosure": {
            "accessed_evaluation_private": False,
            "used_coco_ground_truth_for_features": False,
            "pretrained_weights_coco_exposure_acknowledged": True,
        },
    }

    feature_summary = {
        "project": config["project"]["name"],
        "phase": 2,
        "generated_at_utc": generated_at,
        "manifest_sha256": manifest_sha256,
        "num_images_processed": clip_summary["num_images"],
        "clip": {
            "shape": [clip_summary["num_images"], clip_summary["embedding_dim"]],
            "dtype": clip_summary["dtype"],
            "device_used": clip_summary["device_used"],
            "device_mode": clip_summary["device_mode"],
            "batch_size": clip_summary["batch_size"],
            "cache_hits": clip_summary["cache_hits"],
            "newly_encoded": clip_summary["newly_encoded"],
            "inference_time_seconds": clip_summary["inference_time_seconds"],
            "embeddings_sha256": clip_summary["embeddings_sha256"],
            "index_sha256": clip_summary["index_sha256"],
        },
        "yolo": {
            "num_images": yolo_summary["num_images"],
            "total_detections": yolo_summary["total_detections"],
            "detections_by_class": yolo_summary["detections_by_class"],
            "device_used": yolo_summary["device_used"],
            "device_mode": yolo_summary["device_mode"],
            "batch_size": yolo_summary["batch_size"],
            "cache_hits": yolo_summary["cache_hits"],
            "newly_inferred": yolo_summary["newly_inferred"],
            "inference_time_seconds": yolo_summary["inference_time_seconds"],
            "detections_sha256": yolo_summary["detections_sha256"],
        },
    }

    model_info_path = resolve_path(root, config["paths"]["model_info_json"])
    feature_summary_path = resolve_path(root, config["paths"]["feature_summary_json"])
    model_info_path.parent.mkdir(parents=True, exist_ok=True)
    model_info_path.write_text(json.dumps(model_info, indent=2, ensure_ascii=False), encoding="utf-8")
    feature_summary_path.write_text(json.dumps(feature_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return {"model_info": model_info, "feature_summary": feature_summary}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 2 feature index for Day16-DriveSearch.")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to experiment YAML config.")
    args = parser.parse_args()

    result = run_build_index(config_path=args.config)
    print(json.dumps(result["feature_summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
