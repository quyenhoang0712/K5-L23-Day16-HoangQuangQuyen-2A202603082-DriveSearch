"""V3 Spatial Search for Day16-DriveSearch.

Computes 2D bounding-box spatial reasoning across all (person, car) pairs:
- Object-size-normalized edge distance
- Vertical overlap ratio along the y-axis
- Relative 2D position & horizontal adjacency

IMPORTANT: 2D bounding-box proximity is NOT evidence of physical 3D distance,
motion, or parked state in static images.
"""

from __future__ import annotations

import math
from typing import Any

from src.class_search import build_seed_tie_ranks


def compute_pair_spatial_metrics(
    person_box_xyxy: list[float],
    car_box_xyxy: list[float],
    edge_distance_decay: float = 0.75,
    weights: dict[str, float] | None = None,
    min_vertical_overlap_for_side_by_side: float = 0.15,
) -> dict[str, Any]:
    """Compute 2D spatial proximity, vertical overlap, and relative position for one (person, car) pair."""
    px1, py1, px2, py2 = [float(v) for v in person_box_xyxy]
    cx1, cy1, cx2, cy2 = [float(v) for v in car_box_xyxy]

    pw = max(px2 - px1, 1.0)
    ph = max(py2 - py1, 1.0)
    cw = max(cx2 - cx1, 1.0)
    ch = max(cy2 - cy1, 1.0)

    dx = max(0.0, max(px1, cx1) - min(px2, cx2))
    dy = max(0.0, max(py1, cy1) - min(py2, cy2))
    edge_gap = math.hypot(dx, dy)

    person_diag = math.hypot(pw, ph)
    car_diag = math.hypot(cw, ch)
    ref_scale = max(person_diag, car_diag, 1.0)
    norm_edge_dist = edge_gap / ref_scale
    proximity_score = math.exp(-norm_edge_dist / max(edge_distance_decay, 1e-6))

    v_inter = max(0.0, min(py2, cy2) - max(py1, cy1))
    vertical_overlap_ratio = min(1.0, v_inter / max(min(ph, ch), 1.0))

    p_cx = 0.5 * (px1 + px2)
    p_cy = 0.5 * (py1 + py2)
    c_cx = 0.5 * (cx1 + cx2)
    c_cy = 0.5 * (cy1 + cy2)
    h_gap_norm = dx / max(pw, cw, 1.0)

    if vertical_overlap_ratio >= min_vertical_overlap_for_side_by_side:
        horizontal_adjacency = math.exp(-h_gap_norm)
        if dx > 0.0:
            relative_position = "left_of_car" if p_cx < c_cx else "right_of_car"
        else:
            relative_position = "side_overlapping_car"
    else:
        horizontal_adjacency = 0.25 * math.exp(-h_gap_norm)
        relative_position = "above_car" if p_cy < c_cy else "below_car"

    w_cfg = weights or {"proximity": 0.50, "vertical_overlap": 0.30, "horizontal_adjacency": 0.20}
    w_prox = float(w_cfg.get("proximity", 0.50))
    w_vov = float(w_cfg.get("vertical_overlap", 0.30))
    w_hadj = float(w_cfg.get("horizontal_adjacency", 0.20))
    w_sum = max(w_prox + w_vov + w_hadj, 1e-8)

    raw_score = (
        w_prox * proximity_score
        + w_vov * vertical_overlap_ratio
        + w_hadj * horizontal_adjacency
    ) / w_sum
    spatial_score = max(0.0, min(1.0, raw_score))

    if not math.isfinite(spatial_score):
        raise ValueError("Non-finite spatial score computed")

    return {
        "spatial_score": round(spatial_score, 6),
        "normalized_edge_distance": round(norm_edge_dist, 6),
        "proximity_score": round(proximity_score, 6),
        "vertical_overlap_ratio": round(vertical_overlap_ratio, 6),
        "horizontal_adjacency": round(horizontal_adjacency, 6),
        "relative_position": relative_position,
    }


def score_image_spatial(
    rec: dict[str, Any],
    min_person_conf: float = 0.25,
    min_car_conf: float = 0.25,
    edge_distance_decay: float = 0.75,
    weights: dict[str, float] | None = None,
    min_vertical_overlap_for_side_by_side: float = 0.15,
) -> dict[str, Any]:
    """Evaluate all (person, car) pairs in one image and return the highest-scoring pair."""
    dets = rec.get("detections", [])
    persons = [d for d in dets if d["class_name"] == "person" and float(d["confidence"]) >= min_person_conf]
    cars = [d for d in dets if d["class_name"] == "car" and float(d["confidence"]) >= min_car_conf]

    if not persons or not cars:
        return {
            "has_person_car_pair": False,
            "person_count": len(persons),
            "car_count": len(cars),
            "num_pairs_evaluated": 0,
            "spatial_score": 0.0,
            "normalized_edge_distance": None,
            "vertical_overlap_ratio": 0.0,
            "horizontal_adjacency": 0.0,
            "relative_position": "missing_person_or_car",
            "physical_distance_inferred": False,
        }

    best_metrics: dict[str, Any] | None = None
    for p in persons:
        for c in cars:
            metrics = compute_pair_spatial_metrics(
                person_box_xyxy=p["bbox_xyxy"],
                car_box_xyxy=c["bbox_xyxy"],
                edge_distance_decay=edge_distance_decay,
                weights=weights,
                min_vertical_overlap_for_side_by_side=min_vertical_overlap_for_side_by_side,
            )
            if best_metrics is None or metrics["spatial_score"] > best_metrics["spatial_score"]:
                best_metrics = metrics

    assert best_metrics is not None
    return {
        "has_person_car_pair": True,
        "person_count": len(persons),
        "car_count": len(cars),
        "num_pairs_evaluated": len(persons) * len(cars),
        **best_metrics,
        "physical_distance_inferred": False,
    }


def rank_spatial_search(
    records: list[dict[str, Any]],
    spatial_cfg: dict[str, Any] | None = None,
    seed: int = 82,
) -> list[dict[str, Any]]:
    """Rank images by 2D (person, car) spatial reasoning score descending."""
    cfg = spatial_cfg or {}
    min_p = float(cfg.get("min_person_conf", 0.25))
    min_c = float(cfg.get("min_car_conf", 0.25))
    decay = float(cfg.get("edge_distance_decay", 0.75))
    weights = cfg.get("weights")
    min_vov = float(cfg.get("min_vertical_overlap_for_side_by_side", 0.15))

    tie_ranks = build_seed_tie_ranks([str(r["image_id"]) for r in records], seed=seed)
    scored: list[dict[str, Any]] = []
    for rec in records:
        img_id = str(rec["image_id"])
        sp = score_image_spatial(
            rec=rec,
            min_person_conf=min_p,
            min_car_conf=min_c,
            edge_distance_decay=decay,
            weights=weights,
            min_vertical_overlap_for_side_by_side=min_vov,
        )
        scored.append(
            {
                "image_id": img_id,
                "file_name": rec["file_name"],
                "relative_path": rec["relative_path"],
                "split": rec["split"],
                "score": sp["spatial_score"],
                **sp,
                "_tie_rank": tie_ranks[img_id],
            }
        )

    scored.sort(
        key=lambda item: (
            -int(item["has_person_car_pair"]),
            -item["score"],
            -item["vertical_overlap_ratio"],
            item["_tie_rank"],
            item["image_id"],
        )
    )

    results: list[dict[str, Any]] = []
    for rank, item in enumerate(scored, start=1):
        item.pop("_tie_rank", None)
        results.append({"rank": rank, **item})
    return results
