"""Replay development CLIP inference from local weights and check the saved feature lineage."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import open_clip
import torch
from huggingface_hub import try_to_load_from_cache
from PIL import Image

from src.evaluate_development import read_csv
from src.extract_clip import cosine_similarity, l2_normalize
from src.utils import compute_sha256, load_config, resolve_path


def require_close(actual, expected, description, tolerance=1e-5):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0, err_msg=description)


def encode_development_clip(root, records, queries, model_name, tag, batch_size, expected_checksum=None):
    """Encode aligned development images and texts with one locally verified model."""
    directory = (root / "data/development/images").resolve()
    for row in records:
        if row["split"] != "development" or (root / row["relative_path"]).resolve().parent != directory:
            raise ValueError("CLIP audit accepts only development image paths")

    pretrained = open_clip.get_pretrained_cfg(model_name, tag)
    repo = pretrained["hf_hub"].rstrip("/")
    checkpoint = try_to_load_from_cache(repo, "open_clip_model.safetensors")
    if not isinstance(checkpoint, str) or not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Local checkpoint for {repo} is required")
    # Verify the binary before constructing either tower.
    digest = compute_sha256(checkpoint)
    if expected_checksum and digest != expected_checksum:
        raise ValueError("CLIP checkpoint checksum mismatch")
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=checkpoint, device="cpu", image_mean=pretrained["mean"],
        image_std=pretrained["std"], image_interpolation=pretrained["interpolation"],
        image_resize_mode=pretrained["resize_mode"],
    )
    model.eval()
    activations = {
        side: dict(Counter(type(block.mlp.gelu).__name__ for block in tower.resblocks))
        for side, tower in (("image", model.visual.transformer), ("text", model.transformer))
    }
    tokenizer = open_clip.get_tokenizer(model_name)
    tokens = tokenizer(queries)
    with torch.inference_mode():
        texts = model.encode_text(tokens, normalize=True).cpu().numpy()
        fresh = []
        for start in range(0, len(records), batch_size):
            batch = []
            for row in records[start:start + batch_size]:
                with Image.open(root / row["relative_path"]) as im:
                    batch.append(preprocess(im.convert("RGB")))
            fresh.extend(model.encode_image(torch.stack(batch), normalize=True).cpu().numpy())

    images = np.asarray(fresh, dtype=np.float32)
    require_close(np.linalg.norm(images, axis=1), 1, "Fresh image unit norms")
    require_close(np.linalg.norm(texts, axis=1), 1, "Fresh text unit norms")
    diagnostics = {
        "model": model_name, "pretrained": tag, "device": "cpu", "checkpoint_sha256": digest,
        "checkpoint_repo": repo, "open_clip_version": open_clip.__version__,
        "model_quick_gelu": bool(open_clip.get_model_config(model_name).get("quick_gelu", False)),
        "checkpoint_trained_with_quick_gelu": bool(pretrained.get("quick_gelu", False)),
        "architecture": open_clip.get_model_config(model_name),
        "activation_blocks": activations, "image_preprocessing": model.visual.preprocess_cfg,
        "image_transform_steps": [getattr(step, "__name__", type(step).__name__) for step in preprocess.transforms],
        "tokenizer": type(tokenizer).__name__, "token_context_length": tokens.shape[1],
        "token_ids_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
        "development_images_reencoded": len(records),
    }
    return images, texts, diagnostics


def replay_development_clip(root, config, records, images, prompts, saved_v2):
    paths = config["paths"]
    experiment = load_config(resolve_path(root, paths["experiment_config"]))
    feature_paths = experiment["paths"]
    model_info = json.loads(resolve_path(root, feature_paths["model_info_json"]).read_text())["models"]["clip"]
    model_name = config["v2_semantic_search"]["model_name"]
    tag = config["v2_semantic_search"]["pretrained"]
    for cfg in (experiment["features"]["clip"], model_info):
        if (cfg["model_name"], cfg["pretrained"]) != (model_name, tag):
            raise ValueError("Image and text encoder configurations disagree")

    original = config["queries"]["primary_en"]
    fresh, texts, diagnostics = encode_development_clip(
        root, records, [original, *prompts], model_name, tag, experiment["features"]["batch_size"],
    )
    cache = resolve_path(root, feature_paths["cache_dir"]) / "features"
    key = f"{model_name}::{tag}"
    if json.loads((cache / "clip_cache_meta.json").read_text())["model_key"] != key:
        raise ValueError("Image cache model key differs from the requested encoder")
    index = read_csv(resolve_path(root, paths["image_index_csv"]))
    manifest = read_csv(resolve_path(root, paths["manifest_csv"]))
    if len(index) != len(manifest):
        raise ValueError("Manifest and embedding index have different lengths")
    for i, (idx, row) in enumerate(zip(index, manifest, strict=True)):
        if int(idx["embedding_index"]) != i or any(idx[k] != row[k] for k in ("image_id", "split", "relative_path", "sha256")):
            raise ValueError(f"Manifest/embedding index mismatch at position {i}")
    dev = [row for row in manifest if row["split"] == "development"]
    ids = [row["image_id"] for row in records]
    if ids != [row["image_id"] for row in dev]:
        raise ValueError("Development embedding IDs out of order")
    with np.load(cache / "clip_cache.npz") as archive:
        cached_images = [archive[f"{row['image_id']}_{row['sha256']}"] for row in dev]
    query_cache = resolve_path(root, paths["text_query_cache_npz"])
    slots = json.loads(query_cache.with_suffix(".meta.json").read_text())
    with np.load(query_cache) as archive:
        cached_text = archive[slots[f"{key}::{original}"]]
    require_close(np.linalg.norm(images, axis=1), 1, "Image unit norms")
    require_close(np.linalg.norm(texts, axis=1), 1, "Text unit norms")
    require_close(images, cached_images, "Indexed images vs SHA-keyed cache")
    require_close(images, fresh, "Image preprocessing and checkpoint replay")
    require_close(cached_text, texts[:1], "Original text cache vs local checkpoint")

    dot = (images @ cached_text.T).ravel()
    require_close(dot, cosine_similarity(images, cached_text).ravel(), "Cosine vs dot product")
    by_id = dict(zip(ids, dot, strict=True))
    scores = [float(row["score"]) for row in saved_v2]
    require_close(scores, [by_id[row["image_id"]] for row in saved_v2], "Saved V2 scores", 1e-6)
    if scores != sorted(scores, reverse=True):
        raise ValueError("Saved V2 ranking is not descending")

    report = {
        **diagnostics,
        "image_norm_range": [float(v) for v in (np.linalg.norm(images, axis=1).min(), np.linalg.norm(images, axis=1).max())],
        "text_norm_range": [float(v) for v in (np.linalg.norm(texts, axis=1).min(), np.linalg.norm(texts, axis=1).max())],
        "max_image_replay_abs_error": float(np.max(np.abs(images - fresh))),
        "max_text_cache_abs_error": float(np.max(np.abs(cached_text - texts[:1]))),
        "max_saved_cosine_abs_error": float(np.max(np.abs(np.array(scores) - [by_id[r["image_id"]] for r in saved_v2]))),
        "manifest_index_rows_verified": len(index), "dev_image_cache_keys_verified": len(dev),
        "descending_v2_scores_verified": True,
    }
    return cached_text, l2_normalize(texts[1:]), report
