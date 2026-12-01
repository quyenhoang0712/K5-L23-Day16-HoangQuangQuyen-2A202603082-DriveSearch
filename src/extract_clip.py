"""Phase 2 CLIP feature extraction module for Day16-DriveSearch.

Reads ONLY public manifest and image files (never evaluation/private/).
Supports Apple MPS with automatic CPU fallback, batch size 4, torch.inference_mode(),
L2-normalized float32 embeddings, text embedding + cosine similarity helpers,
and SHA-256 keyed caching/resume.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm import tqdm

from src.utils import compute_sha256, load_config, resolve_path


def select_torch_device(prefer_mps: bool = True, fallback_to_cpu: bool = True) -> tuple[str, str]:
    """Select 'mps' if available and numerically stable, otherwise 'cpu' (never CUDA)."""
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            probe = torch.ones((2, 4), device="mps", dtype=torch.float32)
            out = (probe @ probe.T).cpu()
            if torch.isfinite(out).all():
                return "mps", "apple_mps"
        except Exception as exc:
            if not fallback_to_cpu:
                raise RuntimeError(f"Apple MPS unavailable/unstable and CPU fallback disabled: {exc}") from exc
    return "cpu", "cpu_fallback" if prefer_mps else "cpu"


def _release_torch_memory(device: str) -> None:
    gc.collect()
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _read_public_manifest(manifest_path: Path) -> list[dict[str, str]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Public manifest not found: {manifest_path}")
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize float32 vectors along the last axis."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


def cosine_similarity(image_embeddings: np.ndarray, text_embeddings: np.ndarray) -> np.ndarray:
    """Compute cosine similarity matrix between L2-normalized image and text embeddings."""
    img_norm = l2_normalize(image_embeddings)
    txt_norm = l2_normalize(text_embeddings)
    return (img_norm @ txt_norm.T).astype(np.float32)


def encode_text_queries(
    queries: list[str],
    model_name: str = "ViT-B-32",
    pretrained: str = "openai",
    device: str | None = None,
) -> np.ndarray:
    """Encode natural-language text queries into L2-normalized CLIP float32 embeddings."""
    if not queries:
        return np.zeros((0, 512), dtype=np.float32)

    chosen_device = device or select_torch_device()[0]
    model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model = model.to(chosen_device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    try:
        tokens = tokenizer(queries).to(chosen_device)
        with torch.inference_mode():
            feats = model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            result = feats.detach().cpu().numpy().astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite values in CLIP text embeddings")
        return l2_normalize(result)
    finally:
        del model
        _release_torch_memory(chosen_device)


def _load_clip_cache(cache_npz_path: Path, cache_meta_path: Path, expected_model_key: str) -> dict[str, np.ndarray]:
    if not (cache_npz_path.is_file() and cache_meta_path.is_file()):
        return {}
    try:
        meta = json.loads(cache_meta_path.read_text(encoding="utf-8"))
        if meta.get("model_key") != expected_model_key:
            return {}
        data = np.load(cache_npz_path)
        return {key: data[key].astype(np.float32) for key in data.files}
    except Exception:
        return {}


def _save_clip_cache(cache_npz_path: Path, cache_meta_path: Path, model_key: str, cache_map: dict[str, np.ndarray]) -> None:
    cache_npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = cache_npz_path.with_name(cache_npz_path.stem + ".tmp.npz")
    np.savez(tmp_npz, **cache_map)
    tmp_npz.replace(cache_npz_path)
    cache_meta_path.write_text(json.dumps({"model_key": model_key, "count": len(cache_map)}, indent=2), encoding="utf-8")


def run_clip_extraction(
    config_path: str | Path,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Extract L2-normalized CLIP ViT-B/32 float32 embeddings for all manifest images."""
    root = project_root or Path(__file__).resolve().parent.parent
    config = load_config(resolve_path(root, config_path))

    manifest_path = resolve_path(root, config["paths"]["manifest_csv"])
    manifest_rows = _read_public_manifest(manifest_path)

    feat_cfg = config["features"]
    clip_cfg = feat_cfg["clip"]
    model_name = str(clip_cfg["model_name"])
    pretrained = str(clip_cfg["pretrained"])
    batch_size = int(feat_cfg["batch_size"])
    prefer_mps = bool(feat_cfg["prefer_mps"])
    fallback_to_cpu = bool(feat_cfg["fallback_to_cpu"])
    model_key = f"{model_name}::{pretrained}"

    cache_dir = resolve_path(root, config["paths"]["cache_dir"]) / "features"
    cache_npz_path = cache_dir / "clip_cache.npz"
    cache_meta_path = cache_dir / "clip_cache_meta.json"
    cache_map = _load_clip_cache(cache_npz_path, cache_meta_path, model_key)

    pending_rows: list[dict[str, str]] = []
    for row in manifest_rows:
        cache_id = f"{row['image_id']}_{row['sha256']}"
        vec = cache_map.get(cache_id)
        if vec is None or not np.isfinite(vec).all():
            pending_rows.append(row)

    cache_hits = len(manifest_rows) - len(pending_rows)
    device_used, device_mode = select_torch_device(prefer_mps=prefer_mps, fallback_to_cpu=fallback_to_cpu)

    t_start = time.perf_counter()
    if pending_rows:
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        model = model.to(device_used)
        model.eval()
        try:
            with tqdm(total=len(pending_rows), desc=f"CLIP {model_name} ({device_used})") as pbar:
                for start in range(0, len(pending_rows), batch_size):
                    batch = pending_rows[start : start + batch_size]
                    tensors = []
                    for row in batch:
                        img_path = root / row["relative_path"]
                        with Image.open(img_path) as im:
                            tensors.append(preprocess(im.convert("RGB")))

                    batch_tensor = torch.stack(tensors, dim=0)
                    try:
                        with torch.inference_mode():
                            feats = model.encode_image(batch_tensor.to(device_used))
                            feats = feats / feats.norm(dim=-1, keepdim=True)
                            batch_np = feats.detach().cpu().numpy().astype(np.float32)
                        if not np.isfinite(batch_np).all():
                            raise RuntimeError("Non-finite CLIP output on MPS")
                    except Exception:
                        if device_used != "cpu" and fallback_to_cpu:
                            device_used = "cpu"
                            device_mode = "cpu_runtime_fallback"
                            model = model.to("cpu")
                            with torch.inference_mode():
                                feats = model.encode_image(batch_tensor.to("cpu"))
                                feats = feats / feats.norm(dim=-1, keepdim=True)
                                batch_np = feats.detach().cpu().numpy().astype(np.float32)
                        else:
                            raise

                    batch_np = l2_normalize(batch_np)
                    for idx, row in enumerate(batch):
                        cache_id = f"{row['image_id']}_{row['sha256']}"
                        cache_map[cache_id] = batch_np[idx]

                    # Periodic checkpoint so interrupted runs resume cleanly.
                    if ((start // batch_size) + 1) % 5 == 0 or (start + batch_size) >= len(pending_rows):
                        _save_clip_cache(cache_npz_path, cache_meta_path, model_key, cache_map)
                    pbar.update(len(batch))
        finally:
            del model
            _release_torch_memory(device_used)

    inference_seconds = round(time.perf_counter() - t_start, 4)

    ordered_embeddings = np.stack(
        [cache_map[f"{row['image_id']}_{row['sha256']}"] for row in manifest_rows],
        axis=0,
    ).astype(np.float32)
    ordered_embeddings = l2_normalize(ordered_embeddings)

    embeddings_path = resolve_path(root, config["paths"]["image_embeddings_npy"])
    index_path = resolve_path(root, config["paths"]["image_index_csv"])
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, ordered_embeddings)

    norms = np.linalg.norm(ordered_embeddings, axis=1)
    with index_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["embedding_index", "image_id", "file_name", "relative_path", "split", "sha256", "l2_norm"],
        )
        writer.writeheader()
        for idx, row in enumerate(manifest_rows):
            writer.writerow(
                {
                    "embedding_index": idx,
                    "image_id": str(row["image_id"]),
                    "file_name": row["file_name"],
                    "relative_path": row["relative_path"],
                    "split": row["split"],
                    "sha256": row["sha256"],
                    "l2_norm": f"{float(norms[idx]):.6f}",
                }
            )

    return {
        "model_name": model_name,
        "pretrained": pretrained,
        "library": "open-clip-torch",
        "library_version": getattr(open_clip, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "license": "MIT",
        "source": "https://github.com/mlfoundations/open_clip (OpenAI CLIP ViT-B/32 weights)",
        "device_used": device_used,
        "device_mode": device_mode,
        "batch_size": batch_size,
        "num_images": len(manifest_rows),
        "embedding_dim": int(ordered_embeddings.shape[1]),
        "dtype": str(ordered_embeddings.dtype),
        "cache_hits": cache_hits,
        "newly_encoded": len(pending_rows),
        "inference_time_seconds": inference_seconds,
        "embeddings_sha256": compute_sha256(embeddings_path),
        "index_sha256": compute_sha256(index_path),
        "pretrained_exposure_note": (
            "OpenAI CLIP ViT-B/32 was pretrained on WIT-400M web image-text pairs and evaluated across public benchmarks; "
            "it cannot be claimed to have zero prior exposure to COCO-sourced Flickr photos."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract L2-normalized CLIP embeddings for Day16-DriveSearch.")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to experiment YAML config.")
    args = parser.parse_args()

    result = run_clip_extraction(config_path=args.config)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
