"""Evaluate reviewed development rankings with fixed-denominator precision bounds."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils import compute_sha256, load_config, resolve_path

POSITIVE_LABEL = "positive"
NEGATIVE_LABEL = "negative"
UNCERTAIN_LABEL = "uncertain"
OUTSIDE_SCOPE_LABEL = "outside_scope"


def normalize_review_label(row: dict[str, str]) -> str:
    """Normalize a row from evaluation/development_review.csv into a canonical review category."""
    status = str(row.get("review_status", "")).strip().upper()
    if status != "REVIEWED":
        return "pending"

    edge = str(row.get("edge_case_type", "")).strip().lower()
    rel = str(row.get("visual_person_next_to_car", "")).strip()

    if edge == OUTSIDE_SCOPE_LABEL:
        return OUTSIDE_SCOPE_LABEL
    if edge == UNCERTAIN_LABEL or rel == "-1":
        return UNCERTAIN_LABEL
    if rel == "1" or edge == "in_scope_positive":
        return POSITIVE_LABEL
    if rel == "0" or edge == "in_scope_negative":
        return NEGATIVE_LABEL
    return "pending"


CATEGORIES = (POSITIVE_LABEL, NEGATIVE_LABEL, UNCERTAIN_LABEL, OUTSIDE_SCOPE_LABEL, "pending")
OUTSIDE_RULE = "Outside Scope occupies its retrieved rank and counts zero toward the numerator at fixed K."


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_development_inputs(config, root):
    paths = config["paths"]
    review = read_csv(resolve_path(root, paths["development_review_csv"]))
    labels = {row["image_id"]: normalize_review_label(row) for row in review}
    if not labels or len(labels) != len(review) or "" in labels:
        raise ValueError("Expected a nonempty review with unique image IDs")
    if "manifest_csv" in paths:
        manifest = read_csv(resolve_path(root, paths["manifest_csv"]))
        expected = {row["image_id"] for row in manifest if row["split"] == "development"}
        if labels.keys() != expected:
            raise ValueError("Review IDs differ from the development manifest")

    directory = resolve_path(root, paths["development_results_dir"])
    rankings = {}
    for method in ("v1", "v2", "v3", "v4"):
        rows = read_csv(directory / f"ranking_{method}.csv")
        if len(rows) != len(labels) or {row["image_id"] for row in rows} != labels.keys():
            raise ValueError(f"{method} must rank each reviewed development ID exactly once")
        for rank, row in enumerate(rows, 1):
            if int(row["rank"]) != rank or row.get("split", "development") != "development":
                raise ValueError(f"Invalid development ranking in {method}, row {rank}")
        rankings[method] = rows
    return labels, rankings


def precision_at_k(ids, labels, k):
    """Compute bounds only after blind review is complete, preserving retrieved positions."""
    if not 1 <= k <= len(ids):
        raise ValueError(f"K={k} exceeds the valid range for a ranking of {len(ids)}")
    top = ids[:k]
    counts = Counter(labels[i] for i in top)
    pending = list(labels.values()).count("pending")
    metric = {"k": k, "precision": None, "lower_bound": None, "upper_bound": None,
              "positives": counts["positive"], "uncertain": counts["uncertain"],
              "outside_scope": counts["outside_scope"]}
    if pending:
        return {**metric, "status": "BLOCKED_INCOMPLETE_REVIEW", "pending_count": pending,
                "unresolved_top_k_ids": [i for i in top if labels[i] in ("uncertain", "pending")]}
    metric["lower_bound"] = round(counts["positive"] / k, 4)
    metric["upper_bound"] = round((counts["positive"] + counts["uncertain"]) / k, 4)
    if counts["uncertain"]:
        return {**metric, "status": "BLOCKED_UNCERTAIN_IN_TOP_K",
                "uncertain_top_k_ids": [i for i in top if labels[i] == "uncertain"]}
    return {**metric, "status": "COMPUTED", "precision": metric["lower_bound"]}


def ranking_metrics(rows, labels, k_values):
    ids = [row["image_id"] for row in rows]
    return {f"P@{k}": precision_at_k(ids, labels, k) for k in k_values if k <= len(ids)}


def evaluate_development_precision(
    config_path: str | Path = "configs/search.yaml",
    project_root: Path | None = None,
) -> dict[str, Any]:
    root = project_root or Path(__file__).resolve().parent.parent
    config = load_config(resolve_path(root, config_path))
    labels, rankings = read_development_inputs(config, root)
    counts = Counter(labels.values())
    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": "development",
        "all_development_reviewed": counts["pending"] == 0,
        "review_sha256": compute_sha256(resolve_path(root, config["paths"]["development_review_csv"])),
        "review_counts": {"total": len(labels), **{key: counts[key] for key in CATEGORIES}},
        "outside_scope_rule": OUTSIDE_RULE,
        "metrics": {name: ranking_metrics(rows, labels, config["experiment"]["top_k_values"])
                    for name, rows in rankings.items()},
    }
    dev = resolve_path(root, config["paths"]["development_results_dir"])
    out = dev.parent / "optimization" / "development_precision_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute Precision@5/10/20 on reviewed development split.")
    parser.add_argument("--config", default="configs/search.yaml")
    args = parser.parse_args()

    report = evaluate_development_precision(config_path=args.config)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
