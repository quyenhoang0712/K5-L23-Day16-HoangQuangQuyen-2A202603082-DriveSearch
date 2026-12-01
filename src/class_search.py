"""V1 Class Search Baseline for Day16-DriveSearch.

Uses YOLO11n predictions only (never ground-truth annotations). Prioritizes
images containing both 'person' and 'car', with deterministic tie-breaking
seeded by seed=82 and image_id.
"""

from __future__ import annotations

import math
import random
from typing import Any


def build_seed_tie_ranks(image_ids: list[str | int], seed: int = 82) -> dict[str, int]:
    """Generate deterministic tie-break ranks for image IDs from a fixed seed."""
    ordered = sorted(str(i) for i in image_ids)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return {img_id: rank for rank, img_id in enumerate(ordered)}


def rank_class_search(
    records: list[dict[str, Any]],
    required_classes: tuple[str, str] = ("person", "car"),
    seed: int = 82,
) -> list[dict[str, Any]]:
    """Rank images by YOLO class presence and detection confidence (V1 baseline)."""
    cls_a, cls_b = required_classes
    tie_ranks = build_seed_tie_ranks([str(r["image_id"]) for r in records], seed=seed)

    scored: list[dict[str, Any]] = []
    for rec in records:
        img_id = str(rec["image_id"])
        dets = rec.get("detections", [])
        a_dets = [d for d in dets if d["class_name"] == cls_a]
        b_dets = [d for d in dets if d["class_name"] == cls_b]

        has_a = len(a_dets) > 0
        has_b = len(b_dets) > 0
        max_a = max((float(d["confidence"]) for d in a_dets), default=0.0)
        max_b = max((float(d["confidence"]) for d in b_dets), default=0.0)

        if has_a and has_b:
            tier = 2
            score = 2.0 + min(max_a, max_b)
        elif has_a or has_b:
            tier = 1
            score = 1.0 + 0.5 * max(max_a, max_b)
        else:
            tier = 0
            score = 0.0

        if not math.isfinite(score):
            raise ValueError(f"Non-finite V1 score for image_id={img_id}")

        scored.append(
            {
                "image_id": img_id,
                "file_name": rec["file_name"],
                "relative_path": rec["relative_path"],
                "split": rec["split"],
                "score": round(score, 6),
                "tier": tier,
                "has_person": has_a,
                "has_car": has_b,
                "person_count": len(a_dets),
                "car_count": len(b_dets),
                "max_person_conf": round(max_a, 6),
                "max_car_conf": round(max_b, 6),
                "_tie_rank": tie_ranks[img_id],
            }
        )

    scored.sort(
        key=lambda item: (
            -item["tier"],
            -item["score"],
            -(item["person_count"] + item["car_count"]),
            item["_tie_rank"],
            item["image_id"],
        )
    )

    results: list[dict[str, Any]] = []
    for rank, item in enumerate(scored, start=1):
        item.pop("_tie_rank", None)
        results.append({"rank": rank, **item})
    return results
