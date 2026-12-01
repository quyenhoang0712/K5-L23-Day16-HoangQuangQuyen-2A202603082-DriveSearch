"""Run the preregistered Phase 4.2 experiments on the development split."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.audit_dataset import _render_contact_sheet
from src.clip_diagnostics import replay_development_clip
from src.evaluate_development import (
    CATEGORIES, OUTSIDE_RULE, ranking_metrics, read_csv, read_development_inputs,
)
from src.extract_clip import l2_normalize
from src.hybrid_search import rank_hybrid_search
from src.search_engine import load_split_feature_data
from src.semantic_search import rank_semantic_search
from src.utils import compute_sha256, load_config, resolve_path


def prompt_ensemble(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("Expected finite prompt vectors")
    if np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Cannot ensemble a zero prompt vector")
    mean = l2_normalize(vectors).mean(axis=0, keepdims=True)
    if np.linalg.norm(mean) < 1e-8:
        raise ValueError("Prompt mean has no direction")
    return l2_normalize(mean)


def grid_weights(grid):
    for clip in grid["clip"]:
        for confidence in grid["class_confidence"]:
            spatial = 1 - clip - confidence
            if not all(0 <= weight <= 1 for weight in (clip, confidence, spatial)):
                raise ValueError("Weights must be nonnegative and sum to one")
            yield {"clip": clip, "class_confidence": confidence, "spatial": spatial}


def select_trial(names, metrics, k_order):
    def criterion(name):
        return tuple(metrics[name][f"P@{k}"]["lower_bound"] for k in k_order)
    return max(names, key=criterion)


def describe_domain(rankings, labels, sources, domain, ks):
    ids = {i for i in labels if domain == "Combined" or sources[i] == domain}
    counts = Counter(labels[i] for i in ids)
    methods = {}
    for name, rows in rankings.items():
        within = [r for r in rows if r["image_id"] in ids]
        scores = [float(r["score"]) for r in within]
        methods[name] = {
            "score_distribution": dict(zip(("min", "q25", "median", "q75", "max"),
                                           np.percentile(scores, [0, 25, 50, 75, 100]).round(6).tolist())),
            "score_mean": round(float(np.mean(scores)), 6),
            "metrics": ranking_metrics(within, labels, ks),
            "top5_ids": [r["image_id"] for r in within[:5]],
            "top5_source_counts": dict(Counter(sources[r["image_id"]] for r in within[:5])),
        }
    paired = sum(r["yolo_fallback_mode"] == "full_pair" for r in rankings["v4"] if r["image_id"] in ids)
    return {
        "n": len(ids), "counts": {k: counts[k] for k in CATEGORIES},
        "fractions": {k: counts[k] / len(ids) for k in CATEGORIES},
        "images_with_yolo_person_and_car": paired, "methods": methods,
    }


def comparison_csv(path, names, params, metrics):
    rows = []
    for name in names:
        row = {"method": name, **params[name]}
        for metric_name, metric in metrics[name].items():
            for field in ("precision", "lower_bound", "upper_bound", "status", "positives", "uncertain", "outside_scope"):
                row[f"{metric_name}_{field}"] = metric[field]
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_contact_sheets(output, rankings, dev_paths, labels):
    for name in ("v1", "v2", "v3", "v4"):
        items = [{"abs_path": dev_paths[r["image_id"]], "label_1": f"{r['rank']}. {r['image_id']}",
                  "label_2": f"{labels[r['image_id']]}    score {r['score']}"}
                 for r in rankings[name][:10]]
        _render_contact_sheet(items, output / f"top10_{name}.png",
                              f"{name.upper()}  |  Development Top 10",
                              "A person next to a car   /   Post-review analysis", cols=5, rows=2,
                              tile_w=280, tile_h=190)


def run_optimization(config_path="configs/search.yaml", protocol_path="configs/optimization.yaml", project_root=None):
    root = project_root or Path(__file__).resolve().parents[1]
    config_path, protocol_path = (resolve_path(root, p) for p in (config_path, protocol_path))
    config, protocol = load_config(config_path), load_config(protocol_path)
    if config["experiment"]["active_split"] != "development":
        raise ValueError("Optimization requires the development split")
    paths = config["paths"]
    dev_dir = resolve_path(root, paths["development_results_dir"])
    out = dev_dir.parent / "optimization"
    review_path = resolve_path(root, paths["development_review_csv"])
    review_sha = compute_sha256(review_path)
    labels, rankings = read_development_inputs(config, root)
    if "pending" in labels.values():
        raise ValueError("Complete the blind development review before running optimization")
    records, images, manifest_sha = load_split_feature_data(config, root, "development")
    dev_paths = {r["image_id"]: (root / r["relative_path"]).resolve() for r in records}
    if labels.keys() != dev_paths.keys() or any(
        r["split"] != "development" or dev_paths[r["image_id"]].parent != (root / "data/development/images").resolve()
        for r in records
    ):
        raise ValueError("Development features or image paths disagree with the review")

    experiment = load_config(resolve_path(root, paths["experiment_config"]))
    split_manifest = read_csv(resolve_path(root, experiment["paths"]["split_manifest_csv"]))
    sources = {r["image_id"]: r["dataset_source"] for r in split_manifest if r["split"] == "development"}
    if sources.keys() != labels.keys():
        raise ValueError("Development source metadata and review IDs disagree")
    saved = json.loads((dev_dir / "development_summary.json").read_text())
    baseline_hashes = {f"ranking_{k}.csv": compute_sha256(dev_dir / f"ranking_{k}.csv") for k in rankings}
    if baseline_hashes != saved["ranking_csv_sha256"] or manifest_sha != saved["manifest_sha256"]:
        raise ValueError("Baseline rankings do not match the development snapshot")
    original_prompt = config["queries"]["primary_en"]
    if config["experiment"]["seed"] != saved["seed"] or compute_sha256(config_path) != saved["search_config_sha256"]:
        raise ValueError("Search configuration differs from the baseline experiment")

    prompts = protocol["prompts"]
    original_text, vectors, audit = replay_development_clip(root, config, records, images, prompts, rankings["v2"])
    seed = config["experiment"]["seed"]
    params = {"v2": {"prompt": original_prompt}, "v4": dict(config["v4_hybrid_search"]["weights"])}
    prompt_names = ["v2"]
    for index, (prompt, vector) in enumerate(zip(prompts, vectors, strict=True), 1):
        name = f"prompt_{index}"
        params[name] = {"prompt": prompt}
        rankings[name] = rank_semantic_search(records, images, vector[None, :], seed)
        prompt_names.append(name)
    params["ensemble"] = {"prompt": protocol["ensemble"]}
    rankings["ensemble"] = rank_semantic_search(records, images, prompt_ensemble(vectors), seed)
    prompt_names.append("ensemble")

    hybrid_names = ["v4"]
    for index, weights in enumerate(grid_weights(protocol["hybrid_grid"]), 1):
        name = f"hybrid_{index}"
        params[name] = weights
        clip_inputs = (images, original_text) if weights["clip"] else (None, None)
        rankings[name] = rank_hybrid_search(records, *clip_inputs, config["v3_spatial_search"],
                                           {**config["v4_hybrid_search"], "weights": weights}, seed)
        hybrid_names.append(name)
    ks = config["experiment"]["top_k_values"]
    domains = {name: describe_domain(rankings, labels, sources, name, ks)
               for name in ["Combined", *sorted(set(sources.values()))]}
    metrics = {name: data["metrics"] for name, data in domains["Combined"]["methods"].items()}
    k_order = protocol["selection"]["lower_bound_k_order"]
    best = {group: select_trial(names, metrics, k_order) for group, names in (
        ("semantic", prompt_names), ("hybrid", hybrid_names), ("overall", list(rankings))
    )}
    method_parameters = {
        "v1": config["v1_class_search"], "v3": config["v3_spatial_search"], **params,
    }
    summary = {
        "split": "development", "seed": seed, "manifest_sha256": manifest_sha, "review_sha256": review_sha,
        "search_config_sha256": compute_sha256(config_path), "protocol_sha256": compute_sha256(protocol_path),
        "baseline_ranking_sha256": baseline_hashes, "review_counts": domains["Combined"]["counts"],
        "uncertain_ids": [i for i in labels if labels[i] == "uncertain"],
        "selection": protocol["selection"], "recommended": best,
        "recommended_parameters": {group: method_parameters[name]
                                   for group, name in best.items()},
        "trial_order": list(rankings), "parameters_locked": config["experiment"]["parameters_locked"],
        "yolo_conf_threshold": experiment["features"]["yolo"]["conf_threshold"],
        "yolo_iou_threshold": experiment["features"]["yolo"]["iou_threshold"],
        "hybrid_query": original_prompt, "hybrid_fallback": config["v4_hybrid_search"]["partial_class_factor"],
        "spatial_config": config["v3_spatial_search"], "metrics": metrics, "clip_diagnostics": audit,
    }
    if compute_sha256(review_path) != review_sha:
        raise RuntimeError("Review changed during optimization; rerun against the saved decisions")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        comparison_csv(stage / "prompt_comparison.csv", prompt_names, params, metrics)
        comparison_csv(stage / "hybrid_sweep.csv", hybrid_names, params, metrics)
        for file, payload in (("domain_analysis.json", {
            "scope": "Development only. Filter each combined ranking by source, retaining order and score scale.",
            "outside_scope_rule": OUTSIDE_RULE, "review_sha256": review_sha, "domains": domains,
        }), ("optimization_summary.json", summary)):
            (stage / file).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        write_contact_sheets(stage / "contact_sheets", rankings, dev_paths, labels)
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                dest = out / path.relative_to(stage)
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.replace(dest)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/search.yaml")
    parser.add_argument("--protocol", default="configs/optimization.yaml")
    args = parser.parse_args()
    summary = run_optimization(args.config, args.protocol)
    print(json.dumps({k: summary[k] for k in ("review_counts", "uncertain_ids", "recommended", "parameters_locked")},
                     indent=2))
