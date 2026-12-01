"""Phase 3 search engine validator for Day16-DriveSearch.

Verifies zero NaN/Inf, zero duplicate IDs, strict split isolation (no candidate
leakage into development results), Top-K consistency, reproducibility with seed 82,
spatial/hybrid score bounds, Vietnamese->English mapping consistency, blind
development review integrity, and zero access to evaluation/private/.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.class_search import rank_class_search
from src.hybrid_search import rank_hybrid_search
from src.search_engine import load_split_feature_data
from src.semantic_search import get_cached_text_embedding, rank_semantic_search, resolve_retrieval_query
from src.spatial_search import rank_spatial_search
from src.utils import load_config, resolve_path


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def run_search_validation(
    config_path: str | Path,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Run all Phase 3 search validation checks on development outputs."""
    root = project_root or Path(__file__).resolve().parent.parent
    config = load_config(resolve_path(root, config_path))

    errors: list[str] = []
    seed = int(config["experiment"]["seed"])
    top_k_values = [int(k) for k in config["experiment"]["top_k_values"]]

    dev_dir = resolve_path(root, config["paths"]["development_results_dir"])
    dev_records, dev_embeddings, manifest_sha = load_split_feature_data(
        config=config,
        root=root,
        split_name="development",
    )
    expected_dev_ids = {str(r["image_id"]) for r in dev_records}

    # Ensure candidate IDs never appear in development rankings.
    with resolve_path(root, config["paths"]["manifest_csv"]).open("r", newline="", encoding="utf-8") as handle:
        cand_ids = {str(r["image_id"]) for r in csv.DictReader(handle) if r["split"] == "candidate"}

    method_checks: dict[str, Any] = {}
    for method_key in ("v1", "v2", "v3", "v4"):
        csv_path = dev_dir / f"ranking_{method_key}.csv"
        cols, rows = _read_csv_rows(csv_path)

        seen_ids: list[str] = []
        non_finite = 0
        rank_errors = 0
        top_k_errors = 0
        split_leakage = 0
        bounds_errors = 0

        for idx, row in enumerate(rows, start=1):
            img_id = str(row["image_id"])
            seen_ids.append(img_id)
            if row["split"] != "development" or img_id in cand_ids:
                split_leakage += 1
            if int(row["rank"]) != idx:
                rank_errors += 1
            score = float(row["score"])
            if not math.isfinite(score):
                non_finite += 1
            if method_key in ("v3", "v4") and not (0.0 <= score <= 1.0):
                bounds_errors += 1
            for k in top_k_values:
                expected_flag = "True" if idx <= k else "False"
                if row.get(f"top_{k}") != expected_flag:
                    top_k_errors += 1

        duplicates = len(seen_ids) - len(set(seen_ids))
        missing_or_extra = set(seen_ids) != expected_dev_ids

        if non_finite:
            errors.append(f"{method_key}: {non_finite} non-finite scores")
        if duplicates:
            errors.append(f"{method_key}: {duplicates} duplicate image_ids")
        if missing_or_extra:
            errors.append(f"{method_key}: ranked image_ids do not match development set")
        if rank_errors:
            errors.append(f"{method_key}: {rank_errors} rank sequence errors")
        if top_k_errors:
            errors.append(f"{method_key}: {top_k_errors} top_k flag mismatches")
        if split_leakage:
            errors.append(f"{method_key}: {split_leakage} candidate leakage rows detected")
        if bounds_errors:
            errors.append(f"{method_key}: {bounds_errors} out-of-bounds [0,1] scores")

        method_checks[method_key] = {
            "num_rows": len(rows),
            "duplicates": duplicates,
            "non_finite_scores": non_finite,
            "top_k_errors": top_k_errors,
            "split_leakage": split_leakage,
            "bounds_errors": bounds_errors,
        }

    # Check reproducibility (seed=82) and Vietnamese <-> English query equivalence.
    q_en = resolve_retrieval_query(config["queries"]["primary_en"], config["queries"])
    q_vi = resolve_retrieval_query(config["queries"]["primary_vi"], config["queries"])
    vi_mapping_matches_en = q_en["resolved_english_query"] == q_vi["resolved_english_query"]
    if not vi_mapping_matches_en:
        errors.append("Vietnamese query did not map to primary English query")

    text_emb = get_cached_text_embedding(
        english_query=q_en["clip_prompt"],
        cache_npz_path=resolve_path(root, config["paths"]["text_query_cache_npz"]),
        model_name=str(config["v2_semantic_search"]["model_name"]),
        pretrained=str(config["v2_semantic_search"]["pretrained"]),
    )

    repro_ok = True
    for key, fn in (
        ("v1", lambda: rank_class_search(dev_records, tuple(config["v1_class_search"]["required_classes"]), seed=seed)),
        ("v2", lambda: rank_semantic_search(dev_records, dev_embeddings, text_emb, seed=seed)),
        ("v3", lambda: rank_spatial_search(dev_records, config["v3_spatial_search"], seed=seed)),
        (
            "v4",
            lambda: rank_hybrid_search(
                dev_records,
                dev_embeddings,
                text_emb,
                config["v3_spatial_search"],
                config["v4_hybrid_search"],
                seed=seed,
            ),
        ),
    ):
        run_a = fn()
        run_b = fn()
        if run_a != run_b:
            repro_ok = False
            errors.append(f"Reproducibility failed for {key}")
        _, csv_rows = _read_csv_rows(dev_dir / f"ranking_{key}.csv")
        if [str(r["image_id"]) for r in csv_rows] != [str(r["image_id"]) for r in run_a]:
            repro_ok = False
            errors.append(f"Saved CSV order mismatch against deterministic rerun for {key}")

    # Validate blind development_review.csv
    review_path = resolve_path(root, config["paths"]["development_review_csv"])
    rev_cols, rev_rows = _read_csv_rows(review_path)
    rev_ids = {str(r["image_id"]) for r in rev_rows}
    prohibited_review_cols = [c for c in rev_cols if c in ("score", "rank", "v1_rank", "v2_rank", "v3_rank", "v4_rank")]
    review_ok = (
        len(rev_rows) == len(expected_dev_ids)
        and rev_ids == expected_dev_ids
        and len(rev_ids & cand_ids) == 0
        and len(prohibited_review_cols) == 0
    )
    if not review_ok:
        errors.append("evaluation/development_review.csv failed isolation or completeness check")

    # Anti-leakage AST check across all Phase 3 modules
    phase3_files = [
        root / "src" / "class_search.py",
        root / "src" / "semantic_search.py",
        root / "src" / "spatial_search.py",
        root / "src" / "hybrid_search.py",
        root / "src" / "search_engine.py",
    ]
    forbidden_tokens = [
        "evaluation/private",
        "candidate_annotations",
        "development_annotations",
        "instances_val2017",
        "captions_val2017",
    ]
    leakage_hits: list[str] = []
    for pfile in phase3_files:
        tree = ast.parse(pfile.read_text(encoding="utf-8"))
        doc_ids = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    doc_ids.add(id(first.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
                for tok in forbidden_tokens:
                    if tok in node.value:
                        leakage_hits.append(f"{pfile.name}:{tok}")
    if leakage_hits:
        errors.append(f"Forbidden ground-truth references found in Phase 3 modules: {leakage_hits}")

    # Verify candidate official rankings were NOT prematurely generated.
    cand_dir = resolve_path(root, config["paths"]["candidate_results_dir"])
    premature_candidate_files = [
        name for name in ("ranking_v1.csv", "ranking_v2.csv", "ranking_v3.csv", "ranking_v4.csv", "ranking_summary.json")
        if (cand_dir / name).exists()
    ]
    if premature_candidate_files and not bool(config["experiment"].get("parameters_locked", False)):
        errors.append(f"Premature candidate ranking files exist while parameters_locked=false: {premature_candidate_files}")

    report = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": len(errors) == 0,
        "seed": seed,
        "manifest_sha256": manifest_sha,
        "development_count": len(expected_dev_ids),
        "vi_to_en_mapping_verified": vi_mapping_matches_en,
        "reproducibility_verified": repro_ok,
        "development_review_verified": review_ok,
        "anti_leakage_clean": len(leakage_hits) == 0,
        "premature_candidate_files": premature_candidate_files,
        "methods": method_checks,
        "errors": errors,
    }

    out_path = resolve_path(root, config["paths"]["search_validation_json"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Phase 3 search engine outputs on development split.")
    parser.add_argument("--config", default="configs/search.yaml", help="Path to search YAML config.")
    args = parser.parse_args()

    report = run_search_validation(config_path=args.config)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
