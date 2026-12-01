"""Unified Phase 3 search engine orchestrator for Day16-DriveSearch.

Runs V1 (Class Baseline), V2 (CLIP Semantic), V3 (Spatial), and V4 (Hybrid)
on a strictly isolated split ('development' by default; 'candidate' strictly
blocked until parameters_locked=true and --confirm-params-locked is provided).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.class_search import rank_class_search
from src.hybrid_search import rank_hybrid_search
from src.semantic_search import get_cached_text_embedding, rank_semantic_search, resolve_retrieval_query
from src.spatial_search import rank_spatial_search
from src.utils import compute_sha256, load_config, resolve_path


def load_split_feature_data(
    config: dict[str, Any],
    root: Path,
    split_name: str,
) -> tuple[list[dict[str, Any]], np.ndarray, str]:
    """Load public manifest, embeddings, and YOLO detections filtered strictly to split_name."""
    manifest_path = resolve_path(root, config["paths"]["manifest_csv"])
    index_path = resolve_path(root, config["paths"]["image_index_csv"])
    embeddings_path = resolve_path(root, config["paths"]["image_embeddings_npy"])
    detections_path = resolve_path(root, config["paths"]["detections_json"])

    actual_manifest_sha = compute_sha256(manifest_path)
    expected_manifest_sha = str(config["experiment"].get("manifest_sha256", ""))
    if expected_manifest_sha and actual_manifest_sha != expected_manifest_sha:
        raise RuntimeError(
            f"Manifest SHA-256 mismatch! Expected {expected_manifest_sha}, got {actual_manifest_sha}."
        )

    with index_path.open("r", newline="", encoding="utf-8") as handle:
        index_rows = list(csv.DictReader(handle))

    embeddings = np.load(embeddings_path)
    detections_payload = json.loads(detections_path.read_text(encoding="utf-8"))
    det_records = detections_payload.get("records", [])

    if not (len(index_rows) == embeddings.shape[0] == len(det_records)):
        raise ValueError("Feature alignment error across image_index.csv, image_embeddings.npy, and detections.json")

    split_records: list[dict[str, Any]] = []
    split_indices: list[int] = []
    for idx, (idx_row, det_rec) in enumerate(zip(index_rows, det_records)):
        if str(idx_row["image_id"]) != str(det_rec["image_id"]):
            raise ValueError(f"Index alignment mismatch at row {idx}")
        if idx_row["split"] == split_name:
            split_records.append(det_rec)
            split_indices.append(idx)

    if not split_records:
        raise ValueError(f"No records found for split={split_name!r}")

    split_embeddings = embeddings[split_indices].astype(np.float32)
    return split_records, split_embeddings, actual_manifest_sha


def _annotate_top_k(rows: list[dict[str, Any]], top_k_values: list[int]) -> list[dict[str, Any]]:
    annotated: list[dict[str, Any]] = []
    for row in rows:
        rank = int(row["rank"])
        enriched = dict(row)
        for k in top_k_values:
            enriched[f"top_{k}"] = rank <= int(k)
        annotated.append(enriched)
    return annotated


def _write_ranking_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Cannot write empty ranking CSV: {path}")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_development_review_csv(
    review_path: Path,
    dev_records: list[dict[str, Any]],
    seed: int,
) -> bool:
    """Create blind development review CSV ordered deterministically without algorithm scores."""
    if review_path.is_file():
        with review_path.open("r", newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
        if any(r.get("review_status", "").strip() not in ("", "PENDING_USER_REVIEW") for r in existing):
            # Never overwrite human-completed review labels.
            return False

    ordered = sorted(dev_records, key=lambda r: str(r["image_id"]))
    rng = random.Random(seed)
    rng.shuffle(ordered)

    review_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "review_order",
        "image_id",
        "file_name",
        "relative_path",
        "review_status",
        "visual_person_present",
        "visual_car_present",
        "visual_person_next_to_car",
        "edge_case_type",
        "reviewer_notes",
    ]
    with review_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for order_idx, rec in enumerate(ordered, start=1):
            writer.writerow(
                {
                    "review_order": order_idx,
                    "image_id": str(rec["image_id"]),
                    "file_name": rec["file_name"],
                    "relative_path": rec["relative_path"],
                    "review_status": "PENDING_USER_REVIEW",
                    "visual_person_present": "",
                    "visual_car_present": "",
                    "visual_person_next_to_car": "",
                    "edge_case_type": "",
                    "reviewer_notes": "",
                }
            )
    return True


def run_search_pipeline(
    config_path: str | Path,
    project_root: Path | None = None,
    split: str | None = None,
    query: str | None = None,
    confirm_params_locked: bool = False,
) -> dict[str, Any]:
    """Execute V1, V2, V3, and V4 search on the authorized split and export rankings."""
    root = project_root or Path(__file__).resolve().parent.parent
    resolved_cfg_path = resolve_path(root, config_path)
    config = load_config(resolved_cfg_path)

    target_split = split or str(config["experiment"]["active_split"])
    params_locked = bool(config["experiment"].get("parameters_locked", False))
    if target_split == "candidate":
        if not params_locked or not confirm_params_locked:
            raise PermissionError(
                "Candidate ranking is blocked until development review is completed, "
                "parameters_locked=true in configs/search.yaml, and --confirm-params-locked is passed."
            )
    elif target_split != "development":
        raise ValueError(f"Unsupported split {target_split!r}; expected 'development' or 'candidate'.")

    seed = int(config["experiment"]["seed"])
    top_k_values = [int(k) for k in config["experiment"]["top_k_values"]]
    query_text = query or str(config["queries"]["primary_en"])
    query_info = resolve_retrieval_query(query_text, config["queries"])

    split_records, split_embeddings, manifest_sha256 = load_split_feature_data(
        config=config,
        root=root,
        split_name=target_split,
    )

    v2_cfg = config["v2_semantic_search"]
    text_emb = get_cached_text_embedding(
        english_query=query_info["clip_prompt"],
        cache_npz_path=resolve_path(root, config["paths"]["text_query_cache_npz"]),
        model_name=str(v2_cfg["model_name"]),
        pretrained=str(v2_cfg["pretrained"]),
    )

    v1_rows = _annotate_top_k(
        rank_class_search(
            records=split_records,
            required_classes=tuple(config["v1_class_search"]["required_classes"]),
            seed=seed,
        ),
        top_k_values,
    )
    v2_rows = _annotate_top_k(
        rank_semantic_search(
            records=split_records,
            image_embeddings=split_embeddings,
            text_embedding=text_emb,
            seed=seed,
        ),
        top_k_values,
    )
    v3_rows = _annotate_top_k(
        rank_spatial_search(
            records=split_records,
            spatial_cfg=config["v3_spatial_search"],
            seed=seed,
        ),
        top_k_values,
    )
    v4_rows = _annotate_top_k(
        rank_hybrid_search(
            records=split_records,
            image_embeddings=split_embeddings,
            text_embedding=text_emb,
            spatial_cfg=config["v3_spatial_search"],
            hybrid_cfg=config["v4_hybrid_search"],
            seed=seed,
        ),
        top_k_values,
    )

    out_dir = resolve_path(
        root,
        config["paths"]["development_results_dir"]
        if target_split == "development"
        else config["paths"]["candidate_results_dir"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    method_rows = {
        "v1": v1_rows,
        "v2": v2_rows,
        "v3": v3_rows,
        "v4": v4_rows,
    }
    ranking_checksums: dict[str, str] = {}
    for key, rows in method_rows.items():
        csv_path = out_dir / f"ranking_{key}.csv"
        _write_ranking_csv(csv_path, rows)
        ranking_checksums[csv_path.name] = compute_sha256(csv_path)

    review_written = False
    if target_split == "development":
        review_written = _write_development_review_csv(
            review_path=resolve_path(root, config["paths"]["development_review_csv"]),
            dev_records=split_records,
            seed=seed,
        )

    methods_summary: dict[str, Any] = {}
    for key, rows in method_rows.items():
        scores = [float(r["score"]) for r in rows]
        methods_summary[key] = {
            "num_ranked": len(rows),
            "score_min": round(min(scores), 6),
            "score_max": round(max(scores), 6),
            "score_mean": round(sum(scores) / len(scores), 6),
            "top_k_image_ids": {
                str(k): [str(r["image_id"]) for r in rows[:k]] for k in top_k_values
            },
        }

    summary_payload = {
        "project": config["experiment"]["name"],
        "phase": 3,
        "split": target_split,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "parameters_locked": params_locked,
        "manifest_sha256": manifest_sha256,
        "search_config_sha256": compute_sha256(resolved_cfg_path),
        "num_candidate_images_in_split": len(split_records),
        "query": query_info,
        "top_k_values": top_k_values,
        "ranking_csv_sha256": ranking_checksums,
        "methods": methods_summary,
        "development_review_generated": review_written,
        "evaluation_status": (
            "PENDING_USER_DEVELOPMENT_REVIEW"
            if target_split == "development"
            else "CANDIDATE_RANKED_LOCKED_PARAMS"
        ),
    }

    summary_filename = "development_summary.json" if target_split == "development" else "ranking_summary.json"
    (out_dir / summary_filename).write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Day16-DriveSearch Phase 3 retrieval methods V1-V4.")
    parser.add_argument("--config", default="configs/search.yaml", help="Path to search YAML config.")
    parser.add_argument("--split", default=None, choices=["development", "candidate"], help="Split to search.")
    parser.add_argument("--query", default=None, help="English or supported Vietnamese query.")
    parser.add_argument(
        "--confirm-params-locked",
        action="store_true",
        help="Required alongside parameters_locked=true to run candidate ranking.",
    )
    args = parser.parse_args()

    summary = run_search_pipeline(
        config_path=args.config,
        split=args.split,
        query=args.query,
        confirm_params_locked=args.confirm_params_locked,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
