"""Phase 2 YOLO11n object detection module for Day16-DriveSearch.

Reads ONLY public manifest and image files (never evaluation/private/).
Detects person, car, truck, bus, motorcycle, bicycle using pretrained YOLO11n,
storing class_id, class_name, confidence, xyxy, and normalized xyxyn coordinates.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import ultralytics
from tqdm import tqdm
from ultralytics import YOLO

from src.extract_clip import select_torch_device
from src.utils import compute_sha256, load_config, resolve_path


def _release_torch_memory(device: str) -> None:
    gc.collect()
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _read_public_manifest(manifest_path: Path) -> list[dict[str, str]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Public manifest not found: {manifest_path}")
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _load_yolo_cache(cache_path: Path, expected_sig: str) -> dict[str, dict[str, Any]]:
    if not cache_path.is_file():
        return {}
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("cache_signature") != expected_sig:
            return {}
        return dict(payload.get("records", {}))
    except Exception:
        return {}


def _save_yolo_cache(cache_path: Path, cache_sig: str, records: dict[str, dict[str, Any]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(cache_path.stem + ".tmp.json")
    tmp_path.write_text(
        json.dumps({"cache_signature": cache_sig, "records": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(cache_path)


def run_yolo_extraction(
    config_path: str | Path,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Run YOLO11n detection across all public manifest images with batching and caching."""
    root = project_root or Path(__file__).resolve().parent.parent
    config = load_config(resolve_path(root, config_path))

    manifest_path = resolve_path(root, config["paths"]["manifest_csv"])
    manifest_rows = _read_public_manifest(manifest_path)

    feat_cfg = config["features"]
    yolo_cfg = feat_cfg["yolo"]
    model_name = str(yolo_cfg["model_name"])
    conf_threshold = float(yolo_cfg["conf_threshold"])
    iou_threshold = float(yolo_cfg["iou_threshold"])
    target_classes = list(yolo_cfg["target_classes"])
    target_class_set = set(target_classes)
    batch_size = int(feat_cfg["batch_size"])
    prefer_mps = bool(feat_cfg["prefer_mps"])
    fallback_to_cpu = bool(feat_cfg["fallback_to_cpu"])

    cache_sig = json.dumps(
        {
            "model_name": model_name,
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "target_classes": sorted(target_class_set),
        },
        sort_keys=True,
    )
    cache_path = resolve_path(root, config["paths"]["cache_dir"]) / "features" / "yolo_cache.json"
    cache_map = _load_yolo_cache(cache_path, cache_sig)

    pending_rows = [row for row in manifest_rows if f"{row['image_id']}_{row['sha256']}" not in cache_map]
    cache_hits = len(manifest_rows) - len(pending_rows)

    device_used, device_mode = select_torch_device(prefer_mps=prefer_mps, fallback_to_cpu=fallback_to_cpu)

    # Store weights inside data/cache/models so weights remain gitignored & cached cleanly.
    weights_cache_path = resolve_path(root, config["paths"]["cache_dir"]) / "models" / model_name
    weights_cache_path.parent.mkdir(parents=True, exist_ok=True)
    weights_arg = str(weights_cache_path) if weights_cache_path.is_file() else str(weights_cache_path)

    t_start = time.perf_counter()
    class_mapping_used: dict[int, str] = {}

    if pending_rows:
        model = YOLO(weights_arg)
        names_dict = {int(k): str(v) for k, v in model.names.items()}
        target_class_ids = sorted(cid for cid, cname in names_dict.items() if cname in target_class_set)
        class_mapping_used = {cid: names_dict[cid] for cid in target_class_ids}

        try:
            with tqdm(total=len(pending_rows), desc=f"YOLO11n ({device_used})") as pbar:
                for start in range(0, len(pending_rows), batch_size):
                    batch = pending_rows[start : start + batch_size]
                    sources = [str(root / row["relative_path"]) for row in batch]

                    try:
                        with torch.inference_mode():
                            preds = model.predict(
                                source=sources,
                                conf=conf_threshold,
                                iou=iou_threshold,
                                classes=target_class_ids,
                                device=device_used,
                                verbose=False,
                            )
                    except Exception:
                        if device_used != "cpu" and fallback_to_cpu:
                            device_used = "cpu"
                            device_mode = "cpu_runtime_fallback"
                            with torch.inference_mode():
                                preds = model.predict(
                                    source=sources,
                                    conf=conf_threshold,
                                    iou=iou_threshold,
                                    classes=target_class_ids,
                                    device="cpu",
                                    verbose=False,
                                )
                        else:
                            raise

                    for row, pred in zip(batch, preds):
                        width = int(row["width"])
                        height = int(row["height"])
                        detections: list[dict[str, Any]] = []
                        if pred.boxes is not None and len(pred.boxes) > 0:
                            xyxy_arr = pred.boxes.xyxy.detach().cpu().numpy()
                            conf_arr = pred.boxes.conf.detach().cpu().numpy()
                            cls_arr = pred.boxes.cls.detach().cpu().numpy()

                            for box, conf, cls_val in zip(xyxy_arr, conf_arr, cls_arr):
                                cid = int(cls_val)
                                cname = names_dict.get(cid, str(cid))
                                if cname not in target_class_set:
                                    continue
                                x1 = float(max(0.0, min(float(width), float(box[0]))))
                                y1 = float(max(0.0, min(float(height), float(box[1]))))
                                x2 = float(max(0.0, min(float(width), float(box[2]))))
                                y2 = float(max(0.0, min(float(height), float(box[3]))))
                                if x2 <= x1 or y2 <= y1:
                                    continue
                                detections.append(
                                    {
                                        "class_id": cid,
                                        "class_name": cname,
                                        "confidence": round(float(conf), 6),
                                        "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                                        "bbox_xyxyn": [
                                            round(x1 / width, 6),
                                            round(y1 / height, 6),
                                            round(x2 / width, 6),
                                            round(y2 / height, 6),
                                        ],
                                    }
                                )

                        cache_id = f"{row['image_id']}_{row['sha256']}"
                        cache_map[cache_id] = {
                            "image_id": int(row["image_id"]),
                            "file_name": row["file_name"],
                            "relative_path": row["relative_path"],
                            "split": row["split"],
                            "sha256": row["sha256"],
                            "width": width,
                            "height": height,
                            "num_detections": len(detections),
                            "detections": detections,
                        }

                    if ((start // batch_size) + 1) % 5 == 0 or (start + batch_size) >= len(pending_rows):
                        _save_yolo_cache(cache_path, cache_sig, cache_map)
                    pbar.update(len(batch))
        finally:
            del model
            _release_torch_memory(device_used)
    else:
        # Derive canonical COCO class mapping when 100% cached.
        class_mapping_used = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    inference_seconds = round(time.perf_counter() - t_start, 4)

    ordered_records = [cache_map[f"{row['image_id']}_{row['sha256']}"] for row in manifest_rows]
    class_counts: Counter[str] = Counter()
    total_detections = 0
    for rec in ordered_records:
        total_detections += int(rec["num_detections"])
        for det in rec["detections"]:
            class_counts[det["class_name"]] += 1

    detections_payload = {
        "model_name": model_name,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "target_class_mapping": {str(k): v for k, v in sorted(class_mapping_used.items())},
        "num_images": len(ordered_records),
        "total_detections": total_detections,
        "records": ordered_records,
    }
    detections_path = resolve_path(root, config["paths"]["detections_json"])
    detections_path.parent.mkdir(parents=True, exist_ok=True)
    detections_path.write_text(json.dumps(detections_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "model_name": model_name,
        "library": "ultralytics",
        "library_version": getattr(ultralytics, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "license": "AGPL-3.0",
        "source": "https://github.com/ultralytics/ultralytics (YOLO11n COCO pretrained weights)",
        "device_used": device_used,
        "device_mode": device_mode,
        "batch_size": batch_size,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "target_class_mapping": {str(k): v for k, v in sorted(class_mapping_used.items())},
        "num_images": len(ordered_records),
        "total_detections": total_detections,
        "detections_by_class": dict(class_counts),
        "cache_hits": cache_hits,
        "newly_inferred": len(pending_rows),
        "inference_time_seconds": inference_seconds,
        "detections_sha256": compute_sha256(detections_path),
        "pretrained_exposure_note": (
            "YOLO11n was pretrained on the COCO 2017 training dataset (80 object classes); "
            "although trained on train2017 rather than val2017, pretrained weights share COCO domain distribution."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run YOLO11n object detection for Day16-DriveSearch.")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to experiment YAML config.")
    args = parser.parse_args()

    result = run_yolo_extraction(config_path=args.config)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
