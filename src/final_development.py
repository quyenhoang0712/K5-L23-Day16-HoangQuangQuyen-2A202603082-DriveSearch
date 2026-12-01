"""Replay the six Phase 4.3 finalists and run the paired, development-only CLIP audit."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.class_search import rank_class_search
from src.clip_diagnostics import encode_development_clip, require_close
from src.evaluate_development import ranking_metrics, read_csv, read_development_inputs
from src.hybrid_search import rank_hybrid_search
from src.optimize_search import describe_domain, select_trial
from src.search_engine import load_split_feature_data
from src.semantic_search import rank_semantic_search, resolve_retrieval_query
from src.spatial_search import rank_spatial_search
from src.utils import compute_sha256, load_config


def ranking_change(control, variant, ks):
    first = [r["image_id"] for r in control]
    second = [r["image_id"] for r in variant]
    if set(first) != set(second) or len(set(first)) != len(first) or len(first) != len(second):
        raise ValueError("Paired rankings must cover the same unique image IDs")
    positions = {key: rank for rank, key in enumerate(second, 1)}
    offsets = [positions[key] - rank for rank, key in enumerate(first, 1)]
    n = len(first)
    return {
        "positions_changed": sum(d != 0 for d in offsets),
        "mean_absolute_rank_change": sum(abs(d) for d in offsets) / n,
        "max_absolute_rank_change": max(map(abs, offsets)),
        "spearman_rho": round(1 - 6 * sum(d*d for d in offsets) / (n * (n*n - 1)), 6),
        "top_k_shared_count": {str(k): len(set(first[:k]) & set(second[:k])) for k in ks},
    }


def clip_rankings(records, images, texts, config):
    seed = config["experiment"]["seed"]
    spatial = config["v3_spatial_search"]
    original_hybrid = {**config["v4_hybrid_search"], "weights": config["controls"]["original_hybrid_weights"]}
    return {
        "v2": rank_semantic_search(records, images, texts[:1], seed),
        "prompt_4": rank_semantic_search(records, images, texts[1:], seed),
        "v4": rank_hybrid_search(records, images, texts[:1], spatial, original_hybrid, seed),
    }


def compact_ranking(rows):
    return [{"image_id": r["image_id"], "score": r["score"]} for r in rows]


def paired_audit(root, config, records, stored_images, saved_ranks, labels, batch_size):
    clip = config["v2_semantic_search"]
    controls = config["controls"]
    prompts = [controls["original_prompt"], resolve_retrieval_query(controls["original_prompt"], config["queries"])["clip_prompt"]]
    ks = config["experiment"]["top_k_values"]
    encoders, rankings = {}, {}
    for activation, architecture in (("GELU", clip["model_name"]), ("QuickGELU", controls["audit_architecture"])):
        images, texts, info = encode_development_clip(
            root, records, prompts, architecture, clip["pretrained"], batch_size, clip["checkpoint_sha256"],
        )
        if info["activation_blocks"] != {"image": {activation: 12}, "text": {activation: 12}}:
            raise ValueError(f"Unexpected activation in {architecture}")
        if not info["checkpoint_trained_with_quick_gelu"]:
            raise ValueError("Checkpoint metadata disagrees with the planned compatibility audit")
        info["image_embedding_sha256_float32"] = hashlib.sha256(images.tobytes()).hexdigest()
        info["text_embedding_sha256_float32"] = hashlib.sha256(texts.tobytes()).hexdigest()
        encoders[activation] = info
        rankings[activation] = clip_rankings(records, images, texts, config)
        if activation == "GELU":
            require_close(images, stored_images, "Development image replay vs historical GELU cache")
            info["max_image_error_vs_stored_cache"] = float(np.max(np.abs(images - stored_images)))
            for name in ("v2", "v4"):
                saved = saved_ranks[name]
                actual = rankings[activation][name]
                if [r["image_id"] for r in actual] != [r["image_id"] for r in saved]:
                    raise ValueError(f"GELU replay changes archived {name} ordering")
                require_close([r["score"] for r in actual], [float(r["score"]) for r in saved],
                              f"GELU {name} score replay", tolerance=2e-6)
    for field in ("checkpoint_sha256", "image_preprocessing", "token_ids_sha256", "tokenizer"):
        if encoders["GELU"][field] != encoders["QuickGELU"][field]:
            raise ValueError(f"Paired encoders disagree on controlled variable {field}")
    for field in ("embed_dim", "vision_cfg", "text_cfg"):
        if encoders["GELU"]["architecture"][field] != encoders["QuickGELU"]["architecture"][field]:
            raise ValueError(f"Tower architecture differs beyond activation: {field}")
    actual = encoders["GELU"]
    preprocess = clip["preprocessing"]
    observed = actual["image_preprocessing"]
    if (any(observed[key] != preprocess[key] for key in ("mode", "resize_mode", "interpolation"))
            or any(list(observed[key]) != preprocess[key] for key in ("mean", "std", "size"))
            or preprocess["crop"] != "center" or "CenterCrop" not in actual["image_transform_steps"]
            or actual["token_context_length"] != clip["context_length"]
            or actual["tokenizer"] != clip["tokenizer"]):
        raise ValueError("Observed CLIP preprocessing differs from the draft")
    result = {}
    for name, old in rankings["GELU"].items():
        new = rankings["QuickGELU"][name]
        result[name] = {
            **ranking_change(old, new, ks), "quickgelu_metrics": ranking_metrics(new, labels, ks),
            "quickgelu_ranking": compact_ranking(new),
        }
    return rankings["GELU"], {"encoders": encoders, "paired_results": result,
                              "clip_independent_methods": ["v1", "v3", "hybrid_1"]}


def evaluate(config_path="configs/search_final.yaml", project_root=None):
    root = project_root or Path(__file__).resolve().parents[1]
    config = load_config(root / config_path)
    experiment = config["experiment"]
    if experiment["active_split"] != "development" or experiment["parameters_locked"] is not False:
        raise ValueError("This entry point evaluates an unlocked development draft only")
    controls, paths = config["controls"], config["paths"]
    baseline = load_config(root / controls["baseline_config"])
    phase42 = json.loads((root / controls["phase42_summary"]).read_text())
    protocol_path = config["selection"]["protocol"]
    protocol = load_config(root / protocol_path)
    k_order = protocol["selection"]["lower_bound_k_order"]
    names = controls["registered_order"]
    if (set(names) != {"v1", "v2", "v3", "v4", "prompt_4", "hybrid_1"}
            or compute_sha256(root / protocol_path) != phase42["protocol_sha256"]
            or k_order != config["selection"]["lower_bound_k_order"]
            or names != [n for n in phase42["trial_order"] if n in names]):
        raise ValueError("Draft selection policy differs from the registered protocol")
    if (controls["original_prompt"] != baseline["queries"]["primary_en"]
            or controls["original_hybrid_weights"] != baseline["v4_hybrid_search"]["weights"]
            or resolve_retrieval_query(controls["original_prompt"], config["queries"])["clip_prompt"]
            != phase42["recommended_parameters"]["semantic"]["prompt"]
            or config["v4_hybrid_search"]["weights"] != phase42["recommended_parameters"]["hybrid"]):
        raise ValueError("The comparison requires the original controls and Phase 4.2 finalists")
    base_experiment = load_config(root / paths["experiment_config"])
    detector = config["detector"]
    yolo = base_experiment["features"]["yolo"]
    if (detector["confidence"] != yolo["conf_threshold"] or detector["nms_iou"] != yolo["iou_threshold"]
            or detector["target_classes"] != yolo["target_classes"]
            or Path(detector["checkpoint"]).name != yolo["model_name"]
            or config["v3_spatial_search"] != baseline["v3_spatial_search"]
            or experiment["seed"] != phase42["seed"]
            or experiment["top_k_values"] != baseline["experiment"]["top_k_values"]):
        raise ValueError("Detector, thresholds, seed or cutoffs differ from the registered experiment")
    review_path = root / paths["development_review_csv"]
    review_sha = compute_sha256(review_path)
    labels, saved = read_development_inputs({**config, "paths": {
        **paths, "development_results_dir": baseline["paths"]["development_results_dir"],
    }}, root)
    if len(labels) != base_experiment["dataset"]["splits"]["development"] or "pending" in labels.values():
        raise ValueError("Final evaluation requires the complete reviewed development split")
    records, stored_images, manifest_sha = load_split_feature_data(config, root, "development")
    if {r["image_id"] for r in records} != labels.keys() or len(records) != len(labels):
        raise ValueError("Development features and review IDs differ")
    split_path = base_experiment["paths"]["split_manifest_csv"]
    sources = {r["image_id"]: r["dataset_source"] for r in read_csv(root / split_path) if r["split"] == "development"}
    if sources.keys() != labels.keys():
        raise ValueError("Source metadata differs from development review")
    input_files = [config_path, protocol_path, controls["baseline_config"], controls["phase42_summary"],
                   paths["manifest_csv"], split_path, paths["experiment_config"], paths["image_index_csv"],
                   paths["image_embeddings_npy"], paths["detections_json"], paths["development_review_csv"],
                   config["detector"]["checkpoint"]]
    input_hashes = {str(p): compute_sha256(root / p) for p in input_files}
    feature_summary = json.loads((root / base_experiment["paths"]["feature_summary_json"]).read_text())
    for path, digest in ((paths["image_embeddings_npy"], feature_summary["clip"]["embeddings_sha256"]),
                         (paths["image_index_csv"], feature_summary["clip"]["index_sha256"]),
                         (paths["detections_json"], feature_summary["yolo"]["detections_sha256"])):
        if input_hashes[path] != digest:
            raise ValueError(f"Historical feature checksum mismatch: {path}")
    if input_hashes[config["detector"]["checkpoint"]] != config["detector"]["checkpoint_sha256"]:
        raise ValueError("YOLO checkpoint checksum mismatch")
    for file, expected in phase42["baseline_ranking_sha256"].items():
        path = Path(baseline["paths"]["development_results_dir"]) / file
        if compute_sha256(root / path) != expected:
            raise ValueError(f"Baseline ranking changed: {file}")
        input_hashes[str(path)] = expected

    ranks, audit = paired_audit(root, config, records, stored_images, saved, labels, base_experiment["features"]["batch_size"])
    seed, spatial = experiment["seed"], config["v3_spatial_search"]
    ranks["v1"] = rank_class_search(records, tuple(config["v1_class_search"]["required_classes"]), seed)
    ranks["v3"] = rank_spatial_search(records, spatial, seed)
    ranks["hybrid_1"] = rank_hybrid_search(records, None, None, spatial, config["v4_hybrid_search"], seed)
    for name in ("v1", "v3"):
        if [r["image_id"] for r in ranks[name]] != [r["image_id"] for r in saved[name]]:
            raise ValueError(f"Historical {name} rank order differs")
    ks = experiment["top_k_values"]
    domains = {source: describe_domain(ranks, labels, sources, source, ks)
               for source in ["Combined", *sorted(set(sources.values()))]}
    metrics = {name: domains["Combined"]["methods"][name]["metrics"] for name in names}
    if review_sha == phase42["review_sha256"] and any(metrics[n] != phase42["metrics"][n] for n in names):
        raise ValueError("Replay differs from Phase 4.2 on identical review data")
    selected = select_trial(names, metrics, k_order)
    report = {
        "phase": "4.3", "split": "development", "n": len(labels), "review_sha256": review_sha,
        "manifest_sha256": manifest_sha, "evaluation_policy": config["evaluation_policy"],
        "review_counts": domains["Combined"]["counts"], "uncertain_ids": [i for i in labels if labels[i] == "uncertain"],
        "methods": metrics, "rankings": {n: compact_ranking(ranks[n]) for n in names},
        "domains": domains, "architecture_audit": audit,
        "selection": {"lower_bound_k_order": k_order, "trial_order": names, "winner": selected,
                      "vectors": {n: [metrics[n][f"P@{k}"]["lower_bound"] for k in k_order] for n in names}},
    }
    out = root / "results/optimization"
    draft = {
        "status": "DRAFT_AWAITING_USER_CONFIRMATION", "parameters_locked": False,
        "user_confirmation": None, "candidate_ranking_run": False, "primary_method": selected,
        "matches_proposed_primary": selected == config["primary_method"],
        "config_path": str(config_path), "config_sha256": input_hashes[str(config_path)],
        "selection": report["selection"], "proposed_configuration": config, "input_sha256": input_hashes,
    }
    with TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp)
        metrics_path = tmp / "final_development_metrics.json"
        metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        draft["final_development_metrics_sha256"] = compute_sha256(metrics_path)
        lock_path = tmp / "parameter_lock_draft.json"
        lock_path.write_text(json.dumps(draft, indent=2, ensure_ascii=False) + "\n")
        if compute_sha256(review_path) != review_sha:
            raise RuntimeError("Review changed during evaluation; rerun with the current CSV")
        for p in (metrics_path, lock_path):
            p.replace(out / p.name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/search_final.yaml")
    result = evaluate(parser.parse_args().config)
    print(json.dumps(result["selection"], indent=2))
