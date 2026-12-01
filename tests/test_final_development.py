"""Regression checks for the activation comparison, split guard and draft snapshot."""

import json
from pathlib import Path

import pytest

from src.clip_diagnostics import encode_development_clip
from src.evaluate_development import normalize_review_label, ranking_metrics, read_csv
from src.final_development import evaluate, ranking_change
from src.optimize_search import select_trial
from src.utils import compute_sha256, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_paired_rank_change_tracks_order_and_membership():
    rows = [{"image_id": i} for i in "abcd"]
    shift = ranking_change(rows, [rows[i] for i in (1, 0, 3, 2)], [1, 2, 4])
    assert shift["positions_changed"] == 4 and shift["spearman_rho"] == 0.6
    assert shift["top_k_shared_count"] == {"1": 0, "2": 2, "4": 4}
    with pytest.raises(ValueError, match="same unique"):
        ranking_change(rows, [rows[0]] * 4, [2])


def test_activation_audit_rejects_non_dev_path_before_loading_weights(tmp_path):
    record = {"image_id": "sample", "split": "development",
              "relative_path": "data/development/images/../../candidate/images/test.jpg"}
    with pytest.raises(ValueError, match="development image paths"):
        encode_development_clip(tmp_path, [record], ["prompt"], "ViT-B-32", "openai", 4)


@pytest.mark.parametrize("split,locked", [("candidate", "false"), ("development", "true")])
def test_final_run_requires_unlocked_development(tmp_path, split, locked):
    path = tmp_path / "draft.yaml"
    path.write_text(f"experiment: {{active_split: {split}, parameters_locked: {locked}}}")
    with pytest.raises(ValueError, match="unlocked development"):
        evaluate(path, tmp_path)


def test_draft_and_all_reported_precisions_replay_from_saved_ids():
    output = ROOT / "results/optimization"
    metrics_file = output / "final_development_metrics.json"
    lock_file = output / "parameter_lock_draft.json"
    if not metrics_file.exists():
        pytest.skip("Final development snapshot unavailable")
    report, draft = (json.loads(p.read_text()) for p in (metrics_file, lock_file))
    config = load_config(ROOT / draft["config_path"])
    assert config == draft["proposed_configuration"]
    assert draft["config_sha256"] == compute_sha256(ROOT / draft["config_path"])
    assert draft["final_development_metrics_sha256"] == compute_sha256(metrics_file)
    assert draft["parameters_locked"] is False and draft["user_confirmation"] is None
    assert draft["primary_method"] == select_trial(config["controls"]["registered_order"], report["methods"],
                                                  config["selection"]["lower_bound_k_order"])
    csv = ROOT / config["paths"]["development_review_csv"]
    if not csv.exists() or compute_sha256(csv) != report["review_sha256"]:
        pytest.skip("Local review differs from the recorded snapshot")
    labels = {r["image_id"]: normalize_review_label(r) for r in read_csv(csv)}
    ks = config["experiment"]["top_k_values"]
    for name, rows in report["rankings"].items():
        assert {r["image_id"] for r in rows} == labels.keys() and len(rows) == len(labels)
        assert ranking_metrics(rows, labels, ks) == report["methods"][name]
    for name, pair in report["architecture_audit"]["paired_results"].items():
        rows = pair["quickgelu_ranking"]
        assert ranking_metrics(rows, labels, ks) == pair["quickgelu_metrics"]
        assert ranking_change(report["rankings"][name], rows, ks)["top_k_shared_count"] == pair["top_k_shared_count"]


def test_final_config_applies_same_prompt_to_english_and_vietnamese_search():
    from src.semantic_search import resolve_retrieval_query

    queries = load_config(ROOT / "configs/search_final.yaml")["queries"]
    results = [resolve_retrieval_query(queries[key], queries) for key in ("primary_en", "primary_vi")]
    assert results[0]["clip_prompt"] == results[1]["clip_prompt"] == "A street scene with a person beside a car."
    assert results[0]["resolved_english_query"] == results[1]["resolved_english_query"] == "A person next to a car"
    assert resolve_retrieval_query("An empty road", queries)["clip_prompt"] == "An empty road"
