"""Phase 4.4 AI-Assisted Blind Candidate Review evaluator & user-verification builder.

Strictly separated from official Human Review (`evaluation/private/candidate_review.csv`):
- Reads `evaluation/private/candidate_ai_review.csv` (verified image-by-image vision judgments).
- Computes preliminary 6-method metrics (Combined, BDD100K, Wikimedia Commons) into
  `results/candidate/ai_assisted_metrics.json` without modifying locked parameters or rankings.
- Builds the User Verification Queue (`results/candidate/verification_queue.json`) and contact sheets
  (`results/candidate/contact_sheets/verification_page_*.png`) covering Uncertain, Disagreement,
  low-confidence, and a random sample of agreed high/medium-confidence images.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.audit_dataset import _render_contact_sheet
from src.candidate_evaluation import (
    CANDIDATE_METHOD_ORDER,
    _load_candidate_sources,
    candidate_precision_at_k,
    compute_pooled_top_k_ids,
    load_verified_parameter_lock,
)
from src.evaluate_development import CATEGORIES, OUTSIDE_RULE, read_csv
from src.utils import compute_sha256, load_config, resolve_path

AI_TO_CANONICAL = {
    "positive": "positive",
    "negative": "negative",
    "uncertain": "uncertain",
    "outside scope": "outside_scope",
    "outside_scope": "outside_scope",
    "pending": "pending",
}


def load_ai_review_rows(ai_review_path: Path) -> list[dict[str, str]]:
    if not ai_review_path.is_file():
        raise FileNotFoundError(f"AI review CSV not found: {ai_review_path}")
    rows = read_csv(ai_review_path)
    if not rows:
        raise ValueError(f"AI review CSV is empty: {ai_review_path}")
    return rows


def normalize_ai_relevance(value: str) -> str:
    key = value.strip().lower()
    if key not in AI_TO_CANONICAL:
        raise ValueError(f"Unsupported AI relevance label: {value!r}")
    return AI_TO_CANONICAL[key]


def evaluate_ai_assisted_metrics(
    config_path: str | Path = "configs/search_locked.yaml",
    ai_review_path: str | Path = "evaluation/private/candidate_ai_review.csv",
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Compute preliminary 6-method Precision@K and cross-domain bounds from candidate_ai_review.csv."""
    root = project_root or Path(__file__).resolve().parent.parent
    resolved_cfg = resolve_path(root, config_path)
    config = load_config(resolved_cfg)
    lock_path = resolve_path(root, config["paths"]["parameter_lock_json"])
    load_verified_parameter_lock(lock_path, expected_config_path=resolved_cfg)

    cand_dir = resolve_path(root, config["paths"]["candidate_results_dir"])
    summary = json.loads((cand_dir / "ranking_summary.json").read_text(encoding="utf-8"))
    for fname, expected_sha in summary["ranking_csv_sha256"].items():
        if compute_sha256(cand_dir / fname) != expected_sha:
            raise ValueError(f"Candidate ranking checksum changed after export: {fname}")

    sources = _load_candidate_sources(config, root)
    pooled_cross = compute_pooled_top_k_ids(cand_dir, sources, k=20, include_per_domain=True)
    pooled_comb = compute_pooled_top_k_ids(cand_dir, sources, k=20, include_per_domain=False)

    ai_csv = resolve_path(root, str(ai_review_path))
    ai_rows = load_ai_review_rows(ai_csv)
    ai_map = {str(r["image_id"]): r for r in ai_rows}
    if ai_map.keys() != pooled_cross:
        raise ValueError(
            f"AI review IDs ({len(ai_map)}) do not match Mode B2 cross-domain pool ({len(pooled_cross)})"
        )

    labels: dict[str, str] = {}
    for iid in sources:
        if iid in ai_map:
            lbl = normalize_ai_relevance(ai_map[iid]["relevance"])
            if lbl == "pending":
                raise ValueError(f"AI review still has PENDING item: {iid}")
            labels[iid] = lbl
        else:
            labels[iid] = "pending"

    rankings = {m: read_csv(cand_dir / f"ranking_{m}.csv") for m in CANDIDATE_METHOD_ORDER}
    ks = [int(k) for k in config["experiment"]["top_k_values"]]

    domains_out: dict[str, Any] = {}
    for domain in ("Combined", "BDD100K", "Wikimedia Commons"):
        dom_ids = {i for i in sources if domain == "Combined" or sources[i] == domain}
        ai_dom_ids = dom_ids & pooled_cross
        dom_counts = Counter(labels[i] for i in ai_dom_ids)
        methods_out = {}
        for method_key in CANDIDATE_METHOD_ORDER:
            within = [r for r in rankings[method_key] if str(r["image_id"]) in dom_ids]
            within_ids = [str(r["image_id"]) for r in within]
            methods_out[method_key] = {
                "metrics": {f"P@{k}": candidate_precision_at_k(within_ids, labels, sources, k) for k in ks},
                "top20_source_distribution": dict(Counter(sources[i] for i in within_ids[:20])),
            }
        domains_out[domain] = {
            "total_pool_size": len(dom_ids),
            "ai_reviewed_in_mode_b2": len(ai_dom_ids),
            "ai_review_counts": {
                cat: dom_counts[cat] for cat in CATEGORIES if cat != "pending"
            },
            "methods": methods_out,
        }

    status_counts = Counter(r["review_status"] for r in ai_rows)
    agreed = status_counts.get("CROSS_CHECK_AGREED", 0)
    disagreed = status_counts.get("CROSS_CHECK_DISAGREEMENT", 0)
    cross_total = agreed + disagreed

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "4.4",
        "split": "candidate",
        "evaluation_type": "AI_ASSISTED_PRELIMINARY_METRICS",
        "is_official_human_review": False,
        "evaluation_scope": "POOLED_TOP_20_CROSS_DOMAIN_MODE_B2",
        "primary_method": config["primary_method"],
        "parameters_locked": True,
        "parameter_lock_sha256": compute_sha256(lock_path),
        "ai_review_csv_sha256": compute_sha256(ai_csv),
        "pooled_b2_counts": {
            "total_mode_b2": len(pooled_cross),
            "combined_top20_unique": len(pooled_comb),
            "positive": sum(1 for i in pooled_cross if labels[i] == "positive"),
            "negative": sum(1 for i in pooled_cross if labels[i] == "negative"),
            "uncertain": sum(1 for i in pooled_cross if labels[i] == "uncertain"),
            "outside_scope": sum(1 for i in pooled_cross if labels[i] == "outside_scope"),
        },
        "cross_check_summary": {
            "total_cross_checked": cross_total,
            "agreed": agreed,
            "disagreements": disagreed,
            "agreement_rate": round(agreed / cross_total, 4) if cross_total else None,
        },
        "outside_scope_rule": OUTSIDE_RULE,
        "recall_and_map_status": "PROHIBITED_WITHOUT_FULL_160_GROUND_TRUTH",
        "domains": domains_out,
    }

    out_path = cand_dir / "ai_assisted_metrics.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_verification_queue_and_contact_sheets(
    config_path: str | Path = "configs/search_locked.yaml",
    ai_review_path: str | Path = "evaluation/private/candidate_ai_review.csv",
    project_root: Path | None = None,
    seed: int = 82,
    sample_ratio: float = 0.20,
) -> dict[str, Any]:
    """Build user-verification queue and contact sheets for Uncertain/Disagreement/Low-Conf + sample."""
    root = project_root or Path(__file__).resolve().parent.parent
    config = load_config(resolve_path(root, config_path))
    cand_dir = resolve_path(root, config["paths"]["candidate_results_dir"])
    sources = _load_candidate_sources(config, root)
    manifest = {str(r["image_id"]): r["relative_path"] for r in read_csv(resolve_path(root, config["paths"]["manifest_csv"]))}
    ai_rows = load_ai_review_rows(resolve_path(root, str(ai_review_path)))

    flagged: list[tuple[dict[str, str], list[str]]] = []
    agreed_pool: list[dict[str, str]] = []
    for row in ai_rows:
        reasons: list[str] = []
        rel = normalize_ai_relevance(row["relevance"])
        if rel == "uncertain":
            reasons.append("uncertain")
        if row["review_status"] == "CROSS_CHECK_DISAGREEMENT":
            reasons.append("disagreement")
        if row["confidence"].strip().lower() == "low":
            reasons.append("low_confidence")
        if rel == "outside_scope":
            reasons.append("outside_scope")
        if reasons:
            flagged.append((row, reasons))
        else:
            agreed_pool.append(row)

    n_sample = min(len(agreed_pool), max(1, math.ceil(sample_ratio * len(agreed_pool)))) if agreed_pool else 0
    rng = random.Random(seed)
    sampled_rows = rng.sample(agreed_pool, n_sample) if n_sample else []

    combined_queue: list[tuple[dict[str, str], list[str]]] = flagged + [(r, ["agreed_random_sample"]) for r in sampled_rows]
    # Preserve deterministic seed-82 order without any ranking cues
    rng_order = random.Random(seed)
    rng_order.shuffle(combined_queue)

    queue_payload = []
    sheet_items = []
    for idx, (row, reasons) in enumerate(combined_queue, start=1):
        iid = str(row["image_id"])
        rel_path = manifest[iid]
        domain = sources[iid]
        queue_payload.append(
            {
                "verify_order": idx,
                "image_id": iid,
                "relative_path": rel_path,
                "dataset_source": domain,
                "verification_reasons": reasons,
                "ai_relevance": row["relevance"],
                "confidence": row["confidence"],
                "spatial_relationship": row["spatial_relationship"],
                "visual_evidence": row["visual_evidence"],
                "review_notes": row["review_notes"],
                "review_status": row["review_status"],
            }
        )
        sheet_items.append(
            {
                "abs_path": (root / rel_path).resolve(),
                "label_1": f"{idx}. {iid} ({domain})",
                "label_2": f"AI: {row['relevance']} [{row['confidence']}] | {','.join(reasons)}",
            }
        )

    queue_path = cand_dir / "verification_queue.json"
    queue_path.write_text(json.dumps(queue_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sheets_dir = cand_dir / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    per_page = 12
    sheet_paths: list[str] = []
    total_pages = max(1, math.ceil(len(sheet_items) / per_page))
    for page_idx in range(total_pages):
        chunk = sheet_items[page_idx * per_page : (page_idx + 1) * per_page]
        out_img = sheets_dir / f"verification_page_{page_idx + 1:02d}.png"
        _render_contact_sheet(
            chunk,
            out_img,
            f"Candidate AI Verification Queue — Page {page_idx + 1}/{total_pages} ({len(sheet_items)} images)",
            "Uncertain / Disagreement / Low-Confidence / Agreed 20% Sample (No ranking scores)",
            cols=4,
            rows=3,
            tile_w=320,
            tile_h=210,
        )
        sheet_paths.append(str(out_img.relative_to(root)))

    return {
        "verification_queue_path": str(queue_path.relative_to(root)),
        "total_to_verify": len(queue_payload),
        "flagged_count": len(flagged),
        "agreed_random_sample_count": len(sampled_rows),
        "contact_sheets": sheet_paths,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4.4 AI-Assisted Candidate Evaluation & Verification Builder.")
    parser.add_argument("--config", default="configs/search_locked.yaml")
    parser.add_argument("--ai-review", default="evaluation/private/candidate_ai_review.csv")
    args = parser.parse_args()

    metrics = evaluate_ai_assisted_metrics(args.config, args.ai_review)
    ver = build_verification_queue_and_contact_sheets(args.config, args.ai_review)
    print(json.dumps({"ai_counts": metrics["pooled_b2_counts"], "cross_check": metrics["cross_check_summary"], "verification": ver}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
