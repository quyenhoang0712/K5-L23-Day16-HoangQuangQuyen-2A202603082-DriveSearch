"""Phase 4.4 Candidate Parameter Lock & Independent Ranking Validator."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.candidate_evaluation import (
    CANDIDATE_METHOD_ORDER,
    _load_candidate_sources,
    compute_pooled_top_k_ids,
    load_verified_parameter_lock,
)
from src.class_search import rank_class_search
from src.evaluate_development import read_csv
from src.hybrid_search import rank_hybrid_search
from src.search_engine import load_split_feature_data
from src.semantic_search import get_cached_text_embedding, rank_semantic_search
from src.spatial_search import rank_spatial_search
from src.utils import compute_sha256, load_config, resolve_path


def run_candidate_validation(
    config_path: str | Path = "configs/search_locked.yaml",
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Validate parameter lock, candidate rankings, reproducibility, and blind review isolation."""
    root = project_root or Path(__file__).resolve().parent.parent
    resolved_cfg = resolve_path(root, config_path)
    config = load_config(resolved_cfg)
    errors: list[str] = []

    lock_path = resolve_path(root, config["paths"]["parameter_lock_json"])
    lock_payload = load_verified_parameter_lock(lock_path, expected_config_path=resolved_cfg)

    cand_records, cand_embeddings, manifest_sha = load_split_feature_data(config, root, "candidate")
    if manifest_sha != lock_payload["manifest_sha256"]:
        errors.append("Manifest SHA-256 differs from parameter lock")

    dev_review_path = resolve_path(root, config["paths"]["development_review_csv"])
    expected_dev_sha = lock_payload["verified_input_sha256"].get(config["paths"]["development_review_csv"])
    if compute_sha256(dev_review_path) != expected_dev_sha:
        errors.append("Development review CSV was modified after parameter lock!")

    sources = _load_candidate_sources(config, root)
    expected_cand_ids = set(sources.keys())
    with resolve_path(root, config["paths"]["manifest_csv"]).open("r", newline="", encoding="utf-8") as handle:
        dev_ids = {str(r["image_id"]) for r in csv.DictReader(handle) if r["split"] == "development"}

    cand_dir = resolve_path(root, config["paths"]["candidate_results_dir"])
    summary_path = cand_dir / "ranking_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    top_k_values = [int(k) for k in config["experiment"]["top_k_values"]]

    method_checks: dict[str, Any] = {}
    for method_key in CANDIDATE_METHOD_ORDER:
        csv_path = cand_dir / f"ranking_{method_key}.csv"
        if not csv_path.is_file():
            errors.append(f"Missing candidate ranking CSV: {csv_path}")
            continue
        if compute_sha256(csv_path) != summary["ranking_csv_sha256"].get(csv_path.name):
            errors.append(f"Checksum mismatch for {csv_path.name} vs ranking_summary.json")

        rows = read_csv(csv_path)
        seen_ids: list[str] = []
        non_finite = 0
        rank_errors = 0
        top_k_errors = 0
        split_leakage = 0
        bounds_errors = 0

        for idx, row in enumerate(rows, start=1):
            img_id = str(row["image_id"])
            seen_ids.append(img_id)
            if row["split"] != "candidate" or img_id in dev_ids:
                split_leakage += 1
            if int(row["rank"]) != idx:
                rank_errors += 1
            score = float(row["score"])
            if not math.isfinite(score):
                non_finite += 1
            if method_key in ("v3", "v4", "hybrid_1") and not (0.0 <= score <= 1.0):
                bounds_errors += 1
            for k in top_k_values:
                if row.get(f"top_{k}") != ("True" if idx <= k else "False"):
                    top_k_errors += 1

        duplicates = len(seen_ids) - len(set(seen_ids))
        missing_or_extra = set(seen_ids) != expected_cand_ids
        if any((non_finite, duplicates, missing_or_extra, rank_errors, top_k_errors, split_leakage, bounds_errors)):
            errors.append(f"{method_key} failed ranking integrity checks")

        method_checks[method_key] = {
            "num_rows": len(rows),
            "duplicates": duplicates,
            "non_finite_scores": non_finite,
            "top_k_errors": top_k_errors,
            "split_leakage": split_leakage,
            "bounds_errors": bounds_errors,
        }

    # Verify deterministic reproducibility against saved CSV rankings for all 6 methods
    seed = int(config["experiment"]["seed"])
    v2_cfg = config["v2_semantic_search"]
    cache_path = resolve_path(root, config["paths"]["text_query_cache_npz"])
    text_orig_emb = get_cached_text_embedding(
        english_query=str(config["queries"]["original_prompt"]),
        cache_npz_path=cache_path,
        model_name=str(v2_cfg["model_name"]),
        pretrained=str(v2_cfg["pretrained"]),
    )
    text_opt_emb = get_cached_text_embedding(
        english_query=str(config["queries"]["optimized_prompt"]),
        cache_npz_path=cache_path,
        model_name=str(v2_cfg["model_name"]),
        pretrained=str(v2_cfg["pretrained"]),
    )

    repro_fns = {
        "v1": lambda: rank_class_search(cand_records, tuple(config["v1_class_search"]["required_classes"]), seed=seed),
        "v2": lambda: rank_semantic_search(cand_records, cand_embeddings, text_orig_emb, seed=seed),
        "v3": lambda: rank_spatial_search(cand_records, config["v3_spatial_search"], seed=seed),
        "v4": lambda: rank_hybrid_search(
            cand_records, cand_embeddings, text_orig_emb, config["v3_spatial_search"], config["v4_original_search"], seed=seed
        ),
        "prompt_4": lambda: rank_semantic_search(cand_records, cand_embeddings, text_opt_emb, seed=seed),
        "hybrid_1": lambda: rank_hybrid_search(
            cand_records, None, None, config["v3_spatial_search"], config["hybrid_1_search"], seed=seed
        ),
    }

    repro_ok = True
    for method_key, fn in repro_fns.items():
        rerun = fn()
        saved_rows = read_csv(cand_dir / f"ranking_{method_key}.csv")
        if [str(r["image_id"]) for r in saved_rows] != [str(r["image_id"]) for r in rerun]:
            repro_ok = False
            errors.append(f"Reproducibility mismatch for {method_key}")

    # Verify candidate review isolation and schema
    review_path = resolve_path(root, config["paths"]["candidate_review_csv"])
    rev_rows = read_csv(review_path)
    rev_ids = {str(r["image_id"]) for r in rev_rows}
    prohibited_cols = [c for c in (rev_rows[0].keys() if rev_rows else [])
                       if c in ("score", "rank", "v1_rank", "v2_rank", "v3_rank", "v4_rank", "method")]
    review_ok = (
        len(rev_rows) == 160
        and rev_ids == expected_cand_ids
        and len(rev_ids & dev_ids) == 0
        and len(prohibited_cols) == 0
        and all(str(r["relative_path"]).startswith("data/candidate/images/") for r in rev_rows)
    )
    if not review_ok:
        errors.append("evaluation/private/candidate_review.csv failed isolation or completeness checks")

    pooled_comb = compute_pooled_top_k_ids(cand_dir, sources, k=20, include_per_domain=False)
    pooled_cross = compute_pooled_top_k_ids(cand_dir, sources, k=20, include_per_domain=True)

    report = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": len(errors) == 0,
        "phase": "4.4",
        "split": "candidate",
        "seed": seed,
        "parameters_locked": lock_payload["parameters_locked"],
        "primary_method": lock_payload["primary_method"],
        "manifest_sha256": manifest_sha,
        "candidate_count": len(expected_cand_ids),
        "candidate_source_counts": dict(Counter(sources.values())),
        "pooled_top20_combined_count": len(pooled_comb),
        "pooled_top20_cross_domain_count": len(pooled_cross),
        "reproducibility_verified": repro_ok,
        "candidate_review_verified": review_ok,
        "development_review_preserved": compute_sha256(dev_review_path) == expected_dev_sha,
        "methods": method_checks,
        "errors": errors,
    }

    out_path = resolve_path(root, config["paths"]["candidate_validation_json"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Phase 4.4 locked candidate rankings and review isolation.")
    parser.add_argument("--config", default="configs/search_locked.yaml")
    args = parser.parse_args()

    report = run_candidate_validation(config_path=args.config)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
