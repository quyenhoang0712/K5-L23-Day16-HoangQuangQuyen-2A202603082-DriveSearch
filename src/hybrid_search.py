"""V4 Hybrid Search for Day16-DriveSearch.

Combines normalized CLIP semantic similarity, YOLO class confidence, and
2D spatial reasoning score with configurable weights and explicit fallback
handling when YOLO does not detect both person and car.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.class_search import build_seed_tie_ranks
from src.extract_clip import cosine_similarity
from src.spatial_search import score_image_spatial


def normalize_scores_minmax(values: list[float]) -> list[float]:
    """Normalize a list of finite floats into [0.0, 1.0] via min-max scaling."""
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite score encountered before min-max normalization")
    v_min = float(arr.min())
    v_max = float(arr.max())
    span = v_max - v_min
    if span <= 1e-12:
        return [0.5 for _ in values]
    return [float((v - v_min) / span) for v in arr]


def rank_hybrid_search(
    records: list[dict[str, Any]],
    image_embeddings: np.ndarray | None,
    text_embedding: np.ndarray | None,
    spatial_cfg: dict[str, Any] | None = None,
    hybrid_cfg: dict[str, Any] | None = None,
    seed: int = 82,
) -> list[dict[str, Any]]:
    """Rank images using weighted normalized CLIP + class confidence + spatial score."""
    s_cfg = spatial_cfg or {}
    h_cfg = hybrid_cfg or {}
    weights = h_cfg.get("weights", {"clip": 0.45, "class_confidence": 0.20, "spatial": 0.35})
    w_clip = float(weights.get("clip", 0.45))
    w_class = float(weights.get("class_confidence", 0.20))
    w_spatial = float(weights.get("spatial", 0.35))
    w_sum = max(w_clip + w_class + w_spatial, 1e-8)

    partial_factor = float(h_cfg.get("partial_class_factor", 0.25))
    missing_pair_spatial = float(h_cfg.get("missing_pair_spatial_score", 0.0))

    if w_clip:
        if image_embeddings is None or text_embedding is None or len(records) != image_embeddings.shape[0]:
            raise ValueError("Nonzero CLIP weight requires aligned image and text embeddings")
        raw_sims = cosine_similarity(image_embeddings, text_embedding).reshape(-1).tolist()
        norm_clips = normalize_scores_minmax(raw_sims)
    else:
        raw_sims = [None] * len(records)
        norm_clips = [0.0] * len(records)

    min_p = float(s_cfg.get("min_person_conf", 0.25))
    min_c = float(s_cfg.get("min_car_conf", 0.25))
    decay = float(s_cfg.get("edge_distance_decay", 0.75))
    s_weights = s_cfg.get("weights")
    min_vov = float(s_cfg.get("min_vertical_overlap_for_side_by_side", 0.15))

    tie_ranks = build_seed_tie_ranks([str(r["image_id"]) for r in records], seed=seed)
    scored: list[dict[str, Any]] = []

    for rec, raw_sim, norm_clip in zip(records, raw_sims, norm_clips):
        img_id = str(rec["image_id"])
        dets = rec.get("detections", [])
        p_dets = [d for d in dets if d["class_name"] == "person" and float(d["confidence"]) >= min_p]
        c_dets = [d for d in dets if d["class_name"] == "car" and float(d["confidence"]) >= min_c]

        max_p = max((float(d["confidence"]) for d in p_dets), default=0.0)
        max_c = max((float(d["confidence"]) for d in c_dets), default=0.0)

        sp = score_image_spatial(
            rec=rec,
            min_person_conf=min_p,
            min_car_conf=min_c,
            edge_distance_decay=decay,
            weights=s_weights,
            min_vertical_overlap_for_side_by_side=min_vov,
        )

        if p_dets and c_dets:
            class_conf_score = math.sqrt(max_p * max_c)
            spatial_component = float(sp["spatial_score"])
            fallback_mode = "full_pair"
        elif p_dets or c_dets:
            class_conf_score = partial_factor * max(max_p, max_c)
            spatial_component = missing_pair_spatial
            fallback_mode = "single_class_partial"
        else:
            class_conf_score = 0.0
            spatial_component = missing_pair_spatial
            fallback_mode = "no_yolo_target_clip_only" if w_clip else "no_yolo_target"

        hybrid_score = (
            w_clip * norm_clip
            + w_class * class_conf_score
            + w_spatial * spatial_component
        ) / w_sum

        if not math.isfinite(hybrid_score):
            raise ValueError(f"Non-finite V4 hybrid score for image_id={img_id}")

        scored.append(
            {
                "image_id": img_id,
                "file_name": rec["file_name"],
                "relative_path": rec["relative_path"],
                "split": rec["split"],
                "score": round(hybrid_score, 6),
                "clip_raw": round(raw_sim, 6) if raw_sim is not None else None,
                "clip_norm": round(norm_clip, 6) if raw_sim is not None else None,
                "class_conf_score": round(float(class_conf_score), 6),
                "spatial_score": round(float(spatial_component), 6),
                "yolo_fallback_mode": fallback_mode,
                "relative_position": sp["relative_position"],
                "_tie_rank": tie_ranks[img_id],
            }
        )

    scored.sort(key=lambda item: (-item["score"], item["_tie_rank"], item["image_id"]))

    results: list[dict[str, Any]] = []
    for rank, item in enumerate(scored, start=1):
        item.pop("_tie_rank", None)
        results.append({"rank": rank, **item})
    return results
