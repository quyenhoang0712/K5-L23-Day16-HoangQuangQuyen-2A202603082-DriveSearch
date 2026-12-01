"""Phase 4.4 Parameter Lock & Independent Candidate Evaluation for Day16-DriveSearch.

Implements:
1. Official parameter locking (configs/search_locked.yaml -> results/optimization/parameter_lock.json)
   verified against the Phase 4.3 proposal snapshot without overwriting historical artifacts.
2. Independent candidate ranking (n=160: 80 BDD100K + 80 Wikimedia Commons) across all 6 distinct
   comparison methods: V1, V2 (original prompt), V3, V4 (original hybrid), prompt_4 (optimized prompt),
   and hybrid_1 (optimized Class + Spatial).
3. Blind seed-82 candidate review CSV generation (evaluation/private/candidate_review.csv) and pooled
   Top-20 index computation for Combined and Cross-Domain review modes.
4. Strict fixed-denominator Top-K metric computation & cross-domain reporting with zero score fabrication
   and no Recall/mAP computation without complete 160-image ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import open_clip
from huggingface_hub import try_to_load_from_cache

from src.class_search import rank_class_search
from src.evaluate_development import CATEGORIES, OUTSIDE_RULE, normalize_review_label, read_csv
from src.hybrid_search import rank_hybrid_search
from src.search_engine import _annotate_top_k, _write_ranking_csv, load_split_feature_data
from src.semantic_search import get_cached_text_embedding, rank_semantic_search, resolve_retrieval_query
from src.spatial_search import rank_spatial_search
from src.utils import compute_sha256, load_config, resolve_path

CANDIDATE_METHOD_ORDER = ("v1", "v2", "v3", "v4", "prompt_4", "hybrid_1")

REVIEW_FIELDNAMES = [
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


def _verify_clip_checkpoint(v2_cfg: dict[str, Any]) -> str:
    """Verify the local OpenCLIP checkpoint binary against its expected SHA-256."""
    pretrained = open_clip.get_pretrained_cfg(str(v2_cfg["model_name"]), str(v2_cfg["pretrained"]))
    repo = str(pretrained["hf_hub"]).rstrip("/")
    ckpt_name = str(v2_cfg.get("checkpoint_file", "open_clip_model.safetensors"))
    checkpoint = try_to_load_from_cache(repo, ckpt_name)
    if not isinstance(checkpoint, str) or not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Local CLIP checkpoint not found in cache for {repo}/{ckpt_name}")
    actual_sha = compute_sha256(checkpoint)
    expected_sha = str(v2_cfg["checkpoint_sha256"])
    if actual_sha != expected_sha:
        raise ValueError(f"CLIP checkpoint SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
    return actual_sha


def _validate_locked_config_contract(config: dict[str, Any], root: Path) -> dict[str, str]:
    """Validate that configs/search_locked.yaml preserves all confirmed Phase 4.3 hyperparameters."""
    exp = config["experiment"]
    if exp.get("parameters_locked") is not True:
        raise PermissionError("configs/search_locked.yaml must have experiment.parameters_locked: true")
    if exp.get("active_split") != "candidate":
        raise ValueError("configs/search_locked.yaml must target active_split: candidate")
    if config.get("primary_method") != "v1":
        raise ValueError("Confirmed primary_method must be 'v1'")
    if int(exp.get("seed", -1)) != 82:
        raise ValueError("Confirmed seed must be 82")
    if list(exp.get("top_k_values", [])) != [5, 10, 20]:
        raise ValueError("Confirmed top_k_values must be [5, 10, 20]")

    det = config["detector"]
    if float(det.get("confidence", -1)) != 0.25 or float(det.get("nms_iou", -1)) != 0.45:
        raise ValueError("Detector confidence/NMS IoU must stay locked at 0.25 / 0.45")

    v2 = config["v2_semantic_search"]
    if v2.get("model_name") != "ViT-B-32" or v2.get("activation") != "GELU":
        raise ValueError("Primary CLIP branch must stay locked on ViT-B-32 GELU")

    queries = config["queries"]
    orig_prompt = str(queries["original_prompt"])
    opt_prompt = str(queries["optimized_prompt"])
    if orig_prompt == opt_prompt:
        raise ValueError("Original V2 prompt and optimized CLIP prompt must remain distinct")
    if resolve_retrieval_query(queries["primary_en"], queries)["clip_prompt"] != opt_prompt:
        raise ValueError("semantic_prompts mapping must preserve optimized CLIP prompt")

    v4_orig_w = config["v4_original_search"]["weights"]
    hyb_opt_w = config["hybrid_1_search"]["weights"]
    if v4_orig_w != {"clip": 0.45, "class_confidence": 0.20, "spatial": 0.35}:
        raise ValueError("v4_original_search weights must remain 0.45 / 0.20 / 0.35")
    if hyb_opt_w != {"clip": 0.0, "class_confidence": 0.25, "spatial": 0.75}:
        raise ValueError("hybrid_1_search weights must remain 0.00 / 0.25 / 0.75")

    controls = config["controls"]
    draft_path = resolve_path(root, controls["phase43_draft"])
    proposal_path = resolve_path(root, controls["proposal_config"])
    metrics_path = resolve_path(root, controls["phase43_metrics"])
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    proposal = load_config(proposal_path)

    if compute_sha256(proposal_path) != draft["config_sha256"]:
        raise ValueError("Phase 4.3 proposal config checksum changed vs parameter_lock_draft.json")
    if compute_sha256(metrics_path) != draft["final_development_metrics_sha256"]:
        raise ValueError("Phase 4.3 metrics checksum changed vs parameter_lock_draft.json")
    if proposal.get("v3_spatial_search") != config.get("v3_spatial_search"):
        raise ValueError("v3_spatial_search must match Phase 4.3 proposal")
    if proposal.get("v1_class_search") != config.get("v1_class_search"):
        raise ValueError("v1_class_search must match Phase 4.3 proposal")

    verified_hashes: dict[str, str] = {}
    for rel, expected_sha in draft["input_sha256"].items():
        actual_sha = compute_sha256(resolve_path(root, rel))
        if actual_sha != expected_sha:
            raise ValueError(f"Checksum mismatch for locked Phase 4.3 artifact {rel}: {actual_sha} != {expected_sha}")
        verified_hashes[rel] = actual_sha

    clip_ckpt_sha = _verify_clip_checkpoint(v2)
    verified_hashes[f"hf_cache::{v2['checkpoint_repo']}/{v2['checkpoint_file']}"] = clip_ckpt_sha
    return verified_hashes


def verify_and_create_parameter_lock(
    config_path: str | Path = "configs/search_locked.yaml",
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Verify Phase 4.3 artifacts and write official results/optimization/parameter_lock.json."""
    root = project_root or Path(__file__).resolve().parent.parent
    cfg_rel = str(config_path)
    resolved_cfg = resolve_path(root, cfg_rel)
    config = load_config(resolved_cfg)
    verified_hashes = _validate_locked_config_contract(config, root)

    controls = config["controls"]
    draft_path = resolve_path(root, controls["phase43_draft"])
    metrics_path = resolve_path(root, controls["phase43_metrics"])
    lock_path = resolve_path(root, config["paths"]["parameter_lock_json"])

    payload = {
        "status": "LOCKED_FOR_CANDIDATE_EVALUATION",
        "phase": "4.4",
        "parameters_locked": True,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "user_confirmation": {
            "confirmed": True,
            "primary_method": "v1",
            "clip_activation": "GELU",
            "keep_current_feature_cache": True,
            "keep_quickgelu_as_development_ablation": True,
            "further_optimization_prohibited": True,
        },
        "primary_method": config["primary_method"],
        "config_path": cfg_rel,
        "config_sha256": compute_sha256(resolved_cfg),
        "phase43_draft_path": controls["phase43_draft"],
        "phase43_draft_sha256": compute_sha256(draft_path),
        "phase43_metrics_sha256": compute_sha256(metrics_path),
        "manifest_sha256": config["experiment"]["manifest_sha256"],
        "seed": int(config["experiment"]["seed"]),
        "top_k_values": list(config["experiment"]["top_k_values"]),
        "detector": config["detector"],
        "clip": config["v2_semantic_search"],
        "queries": config["queries"],
        "methods": config["methods"],
        "method_parameters": {
            "v1": config["v1_class_search"],
            "v2": {
                "model_name": config["v2_semantic_search"]["model_name"],
                "activation": config["v2_semantic_search"]["activation"],
                "prompt": config["queries"]["original_prompt"],
            },
            "v3": config["v3_spatial_search"],
            "v4": config["v4_original_search"],
            "prompt_4": {
                "model_name": config["v2_semantic_search"]["model_name"],
                "activation": config["v2_semantic_search"]["activation"],
                "prompt": config["queries"]["optimized_prompt"],
            },
            "hybrid_1": config["hybrid_1_search"],
        },
        "ranking_tie_break": config["ranking_tie_break"],
        "evaluation_policy": config["evaluation_policy"],
        "selection": config["selection"],
        "verified_input_sha256": {
            **verified_hashes,
            cfg_rel: compute_sha256(resolved_cfg),
            controls["phase43_draft"]: compute_sha256(draft_path),
            controls["phase43_metrics"]: compute_sha256(metrics_path),
        },
    }

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=lock_path.parent) as tmp:
        tmp_file = Path(tmp) / lock_path.name
        tmp_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_file.replace(lock_path)
    return payload


def load_verified_parameter_lock(
    lock_path: Path,
    expected_config_path: Path | None = None,
) -> dict[str, Any]:
    """Load parameter_lock.json and fail closed unless officially locked and consistent."""
    if not lock_path.is_file():
        raise PermissionError(f"Parameter lock file missing: {lock_path}")
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    if payload.get("parameters_locked") is not True or payload.get("status") != "LOCKED_FOR_CANDIDATE_EVALUATION":
        raise PermissionError("Candidate actions blocked: parameter_lock.json is not officially locked.")
    if expected_config_path is not None:
        if compute_sha256(expected_config_path) != payload.get("config_sha256"):
            raise ValueError("Locked YAML configuration was modified after parameter_lock.json was generated!")
    return payload


def _load_candidate_sources(config: dict[str, Any], root: Path) -> dict[str, str]:
    split_rows = read_csv(resolve_path(root, config["paths"]["split_manifest_csv"]))
    sources = {str(r["image_id"]): str(r["dataset_source"]) for r in split_rows if r["split"] == "candidate"}
    counts = Counter(sources.values())
    if len(sources) != 160 or counts.get("BDD100K") != 80 or counts.get("Wikimedia Commons") != 80:
        raise ValueError(f"Expected 160 candidate images (80 BDD100K + 80 Wikimedia Commons), got {dict(counts)}")
    return sources


def compute_pooled_top_k_ids(
    candidate_results_dir: Path,
    sources: dict[str, str],
    k: int = 20,
    include_per_domain: bool = False,
) -> set[str]:
    """Compute deduplicated union of Top-K image IDs across all 6 candidate ranking files."""
    pooled: set[str] = set()
    domain_names = sorted(set(sources.values()))
    for method in CANDIDATE_METHOD_ORDER:
        rows = read_csv(candidate_results_dir / f"ranking_{method}.csv")
        ids = [str(r["image_id"]) for r in rows]
        pooled.update(ids[:k])
        if include_per_domain:
            for dom in domain_names:
                dom_ids = [img_id for img_id in ids if sources[img_id] == dom]
                pooled.update(dom_ids[:k])
    return pooled


def run_candidate_ranking(
    config_path: str | Path = "configs/search_locked.yaml",
    project_root: Path | None = None,
    confirm_params_locked: bool = False,
) -> dict[str, Any]:
    """Run all 6 locked search methods on the 160-image candidate pool and export reproducible CSVs."""
    root = project_root or Path(__file__).resolve().parent.parent
    resolved_cfg = resolve_path(root, config_path)
    config = load_config(resolved_cfg)
    lock_path = resolve_path(root, config["paths"]["parameter_lock_json"])

    if not confirm_params_locked:
        raise PermissionError("Candidate ranking requires explicit --confirm-params-locked flag.")
    lock_payload = load_verified_parameter_lock(lock_path, expected_config_path=resolved_cfg)

    cand_records, cand_embeddings, manifest_sha = load_split_feature_data(config, root, "candidate")
    if manifest_sha != lock_payload["manifest_sha256"]:
        raise ValueError("Manifest SHA-256 mismatch against parameter lock.")

    sources = _load_candidate_sources(config, root)
    cand_ids = {str(r["image_id"]) for r in cand_records}
    if cand_ids != sources.keys() or len(cand_records) != 160:
        raise ValueError("Candidate feature records disagree with 160-image split manifest.")

    # Verify zero overlap with development images.
    manifest_rows = read_csv(resolve_path(root, config["paths"]["manifest_csv"]))
    dev_ids = {str(r["image_id"]) for r in manifest_rows if r["split"] == "development"}
    if cand_ids & dev_ids:
        raise ValueError("Development/candidate split overlap detected!")

    seed = int(config["experiment"]["seed"])
    top_k_values = [int(k) for k in config["experiment"]["top_k_values"]]
    v2_cfg = config["v2_semantic_search"]
    cache_path = resolve_path(root, config["paths"]["text_query_cache_npz"])

    orig_prompt = str(config["queries"]["original_prompt"])
    opt_prompt = str(config["queries"]["optimized_prompt"])
    text_orig_emb = get_cached_text_embedding(
        english_query=orig_prompt,
        cache_npz_path=cache_path,
        model_name=str(v2_cfg["model_name"]),
        pretrained=str(v2_cfg["pretrained"]),
    )
    text_opt_emb = get_cached_text_embedding(
        english_query=opt_prompt,
        cache_npz_path=cache_path,
        model_name=str(v2_cfg["model_name"]),
        pretrained=str(v2_cfg["pretrained"]),
    )

    def _compute_all() -> dict[str, list[dict[str, Any]]]:
        return {
            "v1": _annotate_top_k(
                rank_class_search(cand_records, tuple(config["v1_class_search"]["required_classes"]), seed=seed),
                top_k_values,
            ),
            "v2": _annotate_top_k(
                rank_semantic_search(cand_records, cand_embeddings, text_orig_emb, seed=seed),
                top_k_values,
            ),
            "v3": _annotate_top_k(
                rank_spatial_search(cand_records, config["v3_spatial_search"], seed=seed),
                top_k_values,
            ),
            "v4": _annotate_top_k(
                rank_hybrid_search(
                    cand_records,
                    cand_embeddings,
                    text_orig_emb,
                    config["v3_spatial_search"],
                    config["v4_original_search"],
                    seed=seed,
                ),
                top_k_values,
            ),
            "prompt_4": _annotate_top_k(
                rank_semantic_search(cand_records, cand_embeddings, text_opt_emb, seed=seed),
                top_k_values,
            ),
            "hybrid_1": _annotate_top_k(
                rank_hybrid_search(
                    cand_records,
                    None,
                    None,
                    config["v3_spatial_search"],
                    config["hybrid_1_search"],
                    seed=seed,
                ),
                top_k_values,
            ),
        }

    pass_a = _compute_all()
    pass_b = _compute_all()
    if pass_a != pass_b:
        raise RuntimeError("Candidate ranking deterministic reproducibility check failed!")

    out_dir = resolve_path(root, config["paths"]["candidate_results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ranking_checksums: dict[str, str] = {}
    methods_summary: dict[str, Any] = {}

    for method_key in CANDIDATE_METHOD_ORDER:
        rows = pass_a[method_key]
        csv_path = out_dir / f"ranking_{method_key}.csv"
        _write_ranking_csv(csv_path, rows)
        ranking_checksums[csv_path.name] = compute_sha256(csv_path)

        scores = [float(r["score"]) for r in rows]
        if not np.isfinite(scores).all() or len(rows) != 160 or {r["image_id"] for r in rows} != cand_ids:
            raise ValueError(f"Invalid candidate ranking output for {method_key}")
        methods_summary[method_key] = {
            "description": config["methods"][method_key],
            "num_ranked": len(rows),
            "score_min": round(min(scores), 6),
            "score_max": round(max(scores), 6),
            "score_mean": round(sum(scores) / len(scores), 6),
            "top_k_image_ids": {str(k): [str(r["image_id"]) for r in rows[:k]] for k in top_k_values},
            "top_k_source_counts": {
                str(k): dict(Counter(sources[str(r["image_id"])] for r in rows[:k])) for k in top_k_values
            },
        }

    pooled_comb = compute_pooled_top_k_ids(out_dir, sources, k=20, include_per_domain=False)
    pooled_cross = compute_pooled_top_k_ids(out_dir, sources, k=20, include_per_domain=True)

    summary = {
        "project": config["experiment"]["name"],
        "phase": "4.4",
        "split": "candidate",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "parameters_locked": True,
        "primary_method": config["primary_method"],
        "parameter_lock_sha256": compute_sha256(lock_path),
        "config_sha256": compute_sha256(resolved_cfg),
        "manifest_sha256": manifest_sha,
        "num_candidate_images": len(cand_records),
        "candidate_source_counts": dict(Counter(sources.values())),
        "reproducibility_verified": True,
        "top_k_values": top_k_values,
        "ranking_csv_sha256": ranking_checksums,
        "pooled_top_20_counts": {
            "combined_unique_images": len(pooled_comb),
            "cross_domain_unique_images": len(pooled_cross),
            "full_candidate_images": len(cand_records),
        },
        "methods": methods_summary,
        "evaluation_status": "CANDIDATE_RANKED_AWAITING_BLIND_REVIEW",
    }

    summary_path = out_dir / "ranking_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def ensure_candidate_review_csv(
    config_path: str | Path = "configs/search_locked.yaml",
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Create blind candidate review CSV shuffled by seed 82 without algorithm scores or ranks."""
    root = project_root or Path(__file__).resolve().parent.parent
    resolved_cfg = resolve_path(root, config_path)
    config = load_config(resolved_cfg)
    lock_path = resolve_path(root, config["paths"]["parameter_lock_json"])
    load_verified_parameter_lock(lock_path, expected_config_path=resolved_cfg)

    cand_records, _, _ = load_split_feature_data(config, root, "candidate")
    sources = _load_candidate_sources(config, root)
    cand_dir = resolve_path(root, config["paths"]["candidate_results_dir"])
    pooled_comb = compute_pooled_top_k_ids(cand_dir, sources, k=20, include_per_domain=False)
    pooled_cross = compute_pooled_top_k_ids(cand_dir, sources, k=20, include_per_domain=True)

    review_path = resolve_path(root, config["paths"]["candidate_review_csv"])
    created_or_reset = False
    if review_path.is_file():
        existing = read_csv(review_path)
        has_human_decisions = any(
            str(r.get("review_status", "")).strip() not in ("", "PENDING_USER_REVIEW") for r in existing
        )
        if not has_human_decisions and len(existing) != len(cand_records):
            created_or_reset = True
    else:
        created_or_reset = True

    if created_or_reset:
        seed = int(config["experiment"]["seed"])
        ordered = sorted(cand_records, key=lambda r: str(r["image_id"]))
        rng = random.Random(seed)
        rng.shuffle(ordered)
        review_path.parent.mkdir(parents=True, exist_ok=True)
        with review_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDNAMES)
            writer.writeheader()
            for idx, rec in enumerate(ordered, start=1):
                writer.writerow(
                    {
                        "review_order": idx,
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

    return {
        "review_csv_path": str(review_path),
        "created_or_reset": created_or_reset,
        "total_candidate_images": len(cand_records),
        "pooled_top20_combined_count": len(pooled_comb),
        "pooled_top20_cross_domain_count": len(pooled_cross),
    }


def candidate_precision_at_k(
    ids: list[str],
    labels: dict[str, str],
    sources: dict[str, str],
    k: int,
) -> dict[str, Any]:
    """Compute fixed-denominator Precision@K on candidate slice without fabricating pending scores."""
    if not 1 <= k <= len(ids):
        raise ValueError(f"K={k} exceeds slice length {len(ids)}")
    top = ids[:k]
    counts = Counter(labels[i] for i in top)
    source_dist = dict(Counter(sources[i] for i in top))
    pending_top = [i for i in top if labels[i] == "pending"]
    metric: dict[str, Any] = {
        "k": k,
        "precision": None,
        "lower_bound": None,
        "upper_bound": None,
        "positives": counts["positive"],
        "negative": counts["negative"],
        "uncertain": counts["uncertain"],
        "outside_scope": counts["outside_scope"],
        "pending_in_top_k": len(pending_top),
        "source_distribution": source_dist,
        "observed_relevance_rate": None,
    }
    if pending_top:
        return {
            **metric,
            "status": "BLOCKED_INCOMPLETE_TOP_K_REVIEW",
            "pending_top_k_ids": pending_top,
        }
    lower = round(counts["positive"] / k, 4)
    upper = round((counts["positive"] + counts["uncertain"]) / k, 4)
    metric["lower_bound"] = lower
    metric["upper_bound"] = upper
    metric["observed_relevance_rate"] = {"lower_bound": lower, "upper_bound": upper}
    if counts["uncertain"] > 0:
        return {
            **metric,
            "status": "BLOCKED_UNCERTAIN_IN_TOP_K",
            "uncertain_top_k_ids": [i for i in top if labels[i] == "uncertain"],
        }
    metric["precision"] = lower
    metric["status"] = "COMPUTED"
    return metric


def evaluate_candidate_precision(
    config_path: str | Path = "configs/search_locked.yaml",
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all 6 locked methods on Combined, BDD100K, and Wikimedia Commons candidate slices."""
    root = project_root or Path(__file__).resolve().parent.parent
    resolved_cfg = resolve_path(root, config_path)
    config = load_config(resolved_cfg)
    lock_path = resolve_path(root, config["paths"]["parameter_lock_json"])
    lock_payload = load_verified_parameter_lock(lock_path, expected_config_path=resolved_cfg)

    cand_dir = resolve_path(root, config["paths"]["candidate_results_dir"])
    summary = json.loads((cand_dir / "ranking_summary.json").read_text(encoding="utf-8"))
    for fname, expected_sha in summary["ranking_csv_sha256"].items():
        if compute_sha256(cand_dir / fname) != expected_sha:
            raise ValueError(f"Candidate ranking checksum changed after export: {fname}")

    review_path = resolve_path(root, config["paths"]["candidate_review_csv"])
    review_rows = read_csv(review_path)
    labels = {str(r["image_id"]): normalize_review_label(r) for r in review_rows}
    sources = _load_candidate_sources(config, root)
    if labels.keys() != sources.keys() or len(review_rows) != 160:
        raise ValueError("Candidate review CSV IDs differ from the 160-image candidate pool.")

    rankings = {m: read_csv(cand_dir / f"ranking_{m}.csv") for m in CANDIDATE_METHOD_ORDER}
    ks = [int(k) for k in config["experiment"]["top_k_values"]]

    pooled_comb = compute_pooled_top_k_ids(cand_dir, sources, k=20, include_per_domain=False)
    pooled_cross = compute_pooled_top_k_ids(cand_dir, sources, k=20, include_per_domain=True)
    all_counts = Counter(labels.values())

    if all_counts["pending"] == 0:
        eval_scope = "FULL_CANDIDATE_160"
    elif all(labels[i] != "pending" for i in pooled_cross):
        eval_scope = "POOLED_TOP_20_CROSS_DOMAIN"
    elif all(labels[i] != "pending" for i in pooled_comb):
        eval_scope = "POOLED_TOP_20_COMBINED"
    else:
        eval_scope = "INCOMPLETE_REVIEW"

    domains_out: dict[str, Any] = {}
    for domain in ("Combined", "BDD100K", "Wikimedia Commons"):
        dom_ids = {i for i in sources if domain == "Combined" or sources[i] == domain}
        dom_counts = Counter(labels[i] for i in dom_ids)
        methods_out = {}
        for method_key in CANDIDATE_METHOD_ORDER:
            within = [r for r in rankings[method_key] if str(r["image_id"]) in dom_ids]
            within_ids = [str(r["image_id"]) for r in within]
            methods_out[method_key] = {
                "metrics": {f"P@{k}": candidate_precision_at_k(within_ids, labels, sources, k) for k in ks},
                "top20_source_distribution": dict(Counter(sources[i] for i in within_ids[:20])),
            }
        domains_out[domain] = {
            "pool_size": len(dom_ids),
            "review_counts": {cat: dom_counts[cat] for cat in CATEGORIES},
            "methods": methods_out,
        }

    confirm_path = review_path.parent / "history" / "human_confirmation_record.json"
    confirmation_info = (
        json.loads(confirm_path.read_text(encoding="utf-8"))
        if confirm_path.is_file()
        else None
    )

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "4.4",
        "split": "candidate",
        "evaluation_source": config["paths"]["candidate_review_csv"],
        "primary_method": config["primary_method"],
        "parameters_locked": True,
        "parameter_lock_sha256": compute_sha256(lock_path),
        "candidate_review_sha256": compute_sha256(review_path),
        "human_verification": confirmation_info,
        "evaluation_scope": eval_scope,
        "pooled_top20_status": {
            "combined_required": len(pooled_comb),
            "combined_reviewed": sum(1 for i in pooled_comb if labels[i] != "pending"),
            "cross_domain_required": len(pooled_cross),
            "cross_domain_reviewed": sum(1 for i in pooled_cross if labels[i] != "pending"),
            "full_160_reviewed": len(labels) - all_counts["pending"],
        },
        "outside_scope_rule": OUTSIDE_RULE,
        "recall_and_map_status": (
            "NOT_IN_LOCKED_TOP_K_PROTOCOL"
            if all_counts["pending"] == 0
            else "PROHIBITED_WITHOUT_FULL_160_GROUND_TRUTH"
        ),
        "domain_bias_note": (
            "Top-K source distributions reflect observed retrieval concentration only; do not infer "
            "model domain bias solely from source counts without full per-domain ground truth and context."
        ),
        "domains": domains_out,
    }

    out_path = cand_dir / "candidate_metrics.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def finalize_confirmed_candidate_review(
    config_path: str | Path = "configs/search_locked.yaml",
    ai_review_path: str | Path = "evaluation/private/candidate_ai_review.csv",
    reviewer_name: str = "Hoàng Quảng Quyền",
    reviewer_id: str = "2A202603082",
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Preserve initial review history and transfer user-confirmed labels into candidate_review.csv."""
    root = project_root or Path(__file__).resolve().parent.parent
    resolved_cfg = resolve_path(root, config_path)
    config = load_config(resolved_cfg)
    lock_path = resolve_path(root, config["paths"]["parameter_lock_json"])
    load_verified_parameter_lock(lock_path, expected_config_path=resolved_cfg)

    review_path = resolve_path(root, config["paths"]["candidate_review_csv"])
    ai_path = resolve_path(root, str(ai_review_path))
    history_dir = review_path.parent / "history"
    history_dir.mkdir(parents=True, exist_ok=True)

    initial_pending_backup = history_dir / "candidate_review_initial_pending.csv"
    initial_ai_backup = history_dir / "candidate_ai_review_initial.csv"
    if not initial_pending_backup.is_file():
        initial_pending_backup.write_bytes(review_path.read_bytes())
    if not initial_ai_backup.is_file():
        initial_ai_backup.write_bytes(ai_path.read_bytes())

    cand_rows = read_csv(review_path)
    ai_rows = read_csv(ai_path)
    ai_by_id = {str(r["image_id"]): r for r in ai_rows}

    confirmed_ids: list[str] = []
    updated_rows: list[dict[str, str]] = []
    for row in cand_rows:
        updated = dict(row)
        iid = str(row["image_id"])
        if iid in ai_by_id:
            ai = ai_by_id[iid]
            rel = str(ai["relevance"]).strip()
            pv = "1" if str(ai["person_visible"]).strip().lower() == "true" else "0"
            cv = "1" if str(ai["car_visible"]).strip().lower() == "true" else "0"
            if rel == "Positive":
                updated["visual_person_present"] = "1"
                updated["visual_car_present"] = "1"
                updated["visual_person_next_to_car"] = "1"
                updated["edge_case_type"] = "in_scope_positive"
            elif rel == "Negative":
                updated["visual_person_present"] = pv
                updated["visual_car_present"] = cv
                updated["visual_person_next_to_car"] = "0"
                updated["edge_case_type"] = "in_scope_negative"
            elif rel == "Uncertain":
                updated["visual_person_present"] = pv
                updated["visual_car_present"] = cv
                updated["visual_person_next_to_car"] = "-1"
                updated["edge_case_type"] = "uncertain"
            elif rel == "Outside Scope":
                updated["visual_person_present"] = "0"
                updated["visual_car_present"] = "0"
                updated["visual_person_next_to_car"] = "0"
                updated["edge_case_type"] = "outside_scope"
            else:
                raise ValueError(f"Unexpected confirmed label {rel!r} for {iid}")

            updated["review_status"] = "REVIEWED"
            updated["reviewer_notes"] = (
                f"HUMAN_VERIFIED | Reviewer: {reviewer_name} | MSHV: {reviewer_id} | "
                f"{ai['visual_evidence']} ({ai['review_notes']})"
            )
            confirmed_ids.append(iid)
        updated_rows.append(updated)

    if len(confirmed_ids) != len(ai_by_id):
        raise ValueError(f"Expected {len(ai_by_id)} confirmed transfers, matched {len(confirmed_ids)}")

    tmp_path = review_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDNAMES)
        writer.writeheader()
        writer.writerows(updated_rows)
    tmp_path.replace(review_path)

    record = {
        "confirmed_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification_status": "HUMAN_VERIFIED",
        "reviewer_name": reviewer_name,
        "reviewer_id": reviewer_id,
        "confirmed_count": len(confirmed_ids),
        "total_candidate_pool": len(updated_rows),
        "pending_non_pooled_count": len(updated_rows) - len(confirmed_ids),
        "initial_candidate_review_sha256": compute_sha256(initial_pending_backup),
        "initial_candidate_ai_review_sha256": compute_sha256(initial_ai_backup),
        "final_candidate_review_sha256": compute_sha256(review_path),
    }
    record_path = history_dir / "human_confirmation_record.json"
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4.4 Candidate Parameter Lock & Evaluation.")
    parser.add_argument("--config", default="configs/search_locked.yaml")
    parser.add_argument(
        "--action",
        required=True,
        choices=["lock", "rank", "init-review", "evaluate", "all"],
    )
    parser.add_argument("--confirm-params-locked", action="store_true")
    args = parser.parse_args()

    if args.action in ("lock", "all"):
        lock = verify_and_create_parameter_lock(args.config)
        print(json.dumps({"locked": lock["parameters_locked"], "status": lock["status"]}, indent=2))
    if args.action in ("rank", "all"):
        summary = run_candidate_ranking(args.config, confirm_params_locked=args.confirm_params_locked)
        print(json.dumps({"ranked": summary["num_candidate_images"], "pooled_top_20": summary["pooled_top_20_counts"]}, indent=2))
    if args.action in ("init-review", "all"):
        rev = ensure_candidate_review_csv(args.config)
        print(json.dumps(rev, indent=2))
    if args.action == "evaluate":
        rep = evaluate_candidate_precision(args.config)
        print(json.dumps({"scope": rep["evaluation_scope"], "pooled_status": rep["pooled_top20_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
