"""Phase 4.2 metric, protocol, split isolation and blind navigation contracts."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.evaluate_development import precision_at_k, read_development_inputs
from src.optimize_search import describe_domain, grid_weights, prompt_ensemble, run_optimization, select_trial
from src.review_app import REVIEW_FIELDNAMES, ReviewSessionStore
from src.utils import compute_sha256

ROOT = Path(__file__).resolve().parents[1]


def test_bounds_keep_outside_in_denominator_and_block_pending_anywhere():
    labels = {"a": "positive", "b": "outside_scope", "c": "uncertain", "d": "negative"}
    ids = list(labels)
    metric = precision_at_k(ids, labels, 3)
    assert metric["precision"] is None and metric["outside_scope"] == 1
    assert metric["uncertain_top_k_ids"] == ["c"]
    assert (metric["lower_bound"], metric["upper_bound"]) == (0.3333, 0.6667)
    assert precision_at_k(ids, labels, 2)["precision"] == 0.5
    labels["d"] = "pending"
    metric = precision_at_k(ids, labels, 2)
    assert metric["precision"] is metric["lower_bound"] is metric["upper_bound"] is None
    with pytest.raises(ValueError):
        precision_at_k(ids, labels, 5)


def test_ensemble_unit_vectors_and_finite_preregistered_grid():
    result = prompt_ensemble([[7., 0.], [0., 1.]])
    np.testing.assert_allclose(result, [[2 ** -0.5, 2 ** -0.5]], rtol=1e-6)
    with pytest.raises(ValueError):
        prompt_ensemble([[1., 0.], [-1., 0.]])
    protocol = yaml.safe_load((ROOT / "configs/optimization.yaml").read_text())
    grid = list(grid_weights(protocol["hybrid_grid"]))
    assert len(protocol["prompts"]) == 5 and len(grid) == 6
    assert all(sum(w.values()) == pytest.approx(1) for w in grid)
    assert sum(w["clip"] == 0 for w in grid) == 2


def test_selection_uses_lower_bounds_then_declared_trial_order():
    scores = {"baseline": [0.7, 1., 1.], "first": [0.8, 0.6, 0.5], "second": [0.8, 0.6, 0.5]}
    ks = [10, 5, 20]
    metrics = {name: {f"P@{k}": {"lower_bound": x, "precision": None} for k, x in zip(ks, vals)}
               for name, vals in scores.items()}
    assert select_trial(scores, metrics, ks) == "first"


def test_stratification_preserves_global_order_and_skips_invalid_k():
    ids = ["a", "b", "c", "d"]
    ranks = [{"image_id": i, "score": s, "yolo_fallback_mode": "full_pair"}
             for i, s in zip(ids, [1., 0.8, 0.6, 0.4])]
    labels = dict(zip(ids, ["negative", "positive", "outside_scope", "uncertain"]))
    sources = dict(zip(ids, ["A", "B", "A", "B"]))
    domain = describe_domain({"v4": ranks}, labels, sources, "B", [1, 2, 3])
    assert domain["counts"]["positive"] == 1 and domain["fractions"]["uncertain"] == 0.5
    assert domain["methods"]["v4"]["top5_ids"] == ["b", "d"]
    metrics = domain["methods"]["v4"]["metrics"]
    assert metrics["P@1"]["precision"] == 1 and metrics["P@2"]["lower_bound"] == 0.5
    assert "P@3" not in metrics


def test_review_filter_search_and_empty_view_leave_csv_intact(tmp_path):
    path = tmp_path / "review.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, REVIEW_FIELDNAMES)
        writer.writeheader()
        for n, label in enumerate(["-1", "1", "-1"]):
            writer.writerow({"image_id": f"id{n}", "relative_path": f"data/development/images/{n}.jpg",
                             "review_status": "REVIEWED", "visual_person_next_to_car": label})
    store = ReviewSessionStore(path, tmp_path)
    original = path.read_bytes()
    assert store.find_image(" ID2 ", True) == 2
    assert store.find_image("id1", True) is None and store.find_image("id1", False) == 1
    assert store.navigate(0, 1, True) == 2
    assert path.read_bytes() == original
    store.apply_judgment(2, "negative")
    assert store.navigate(2, 0, True) == 0
    store.apply_judgment(0, "positive")
    assert store.navigate(0, 0, True) == -1
    assert store.undo(-1) == 0 and store.visible_indices(True) == [0]


def test_optimizer_refuses_candidate_before_loading_features(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("experiment: {active_split: candidate}")
    with pytest.raises(ValueError, match="development split"):
        run_optimization(path, ROOT / "configs/optimization.yaml", tmp_path)


def test_evaluator_rejects_partial_or_duplicate_ranking(tmp_path):
    cfg = {"paths": {"development_results_dir": ".", "development_review_csv": "review.csv"}}
    (tmp_path / "review.csv").write_text("image_id,review_status,visual_person_next_to_car\na,REVIEWED,1\nb,REVIEWED,0\n")
    for body in ("1,a\n", "1,a\n2,a\n"):
        (tmp_path / "ranking_v1.csv").write_text("rank,image_id\n" + body)
        with pytest.raises(ValueError, match="exactly once"):
            read_development_inputs(cfg, tmp_path)


def test_saved_experiment_matches_its_snapshot_and_protocol():
    output = ROOT / "results/optimization"
    if not (output / "optimization_summary.json").exists():
        pytest.skip("Development optimization outputs unavailable")
    summary = json.loads((output / "optimization_summary.json").read_text())
    assert summary["protocol_sha256"] == compute_sha256(ROOT / "configs/optimization.yaml")
    for filename, digest in summary["baseline_ranking_sha256"].items():
        assert digest == compute_sha256(ROOT / "results/development" / filename)
    domains = json.loads((output / "domain_analysis.json").read_text())
    assert domains["review_sha256"] == summary["review_sha256"]
    for filename, group in (("prompt_comparison.csv", "semantic"), ("hybrid_sweep.csv", "hybrid")):
        with (output / filename).open(newline="") as f:
            methods = list(csv.DictReader(f))
        assert len(methods) == 7
        assert select_trial([r["method"] for r in methods], summary["metrics"], [10, 5, 20]) == summary["recommended"][group]
        for row in methods:
            for k in [5, 10, 20]:
                metric = summary["metrics"][row["method"]][f"P@{k}"]
                assert (row[f"P@{k}_precision"] == "") == (metric["precision"] is None)
                assert float(row[f"P@{k}_lower_bound"]) == metric["lower_bound"]


def test_review_saves_preserve_decisions_from_other_windows(tmp_path):
    csv_path = tmp_path / "review.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, REVIEW_FIELDNAMES)
        writer.writeheader()
        for i in range(2):
            writer.writerow({"image_id": str(i), "relative_path": f"data/development/images/{i}.jpg",
                             "review_status": "REVIEWED", "visual_person_next_to_car": "-1"})
    first, second = [ReviewSessionStore(csv_path, tmp_path) for _ in range(2)]
    first.apply_judgment(0, "positive")
    with pytest.raises(ValueError, match="changed on disk"):
        second.apply_judgment(0, "negative")
    second.apply_judgment(1, "negative")
    first.undo(0)
    assert [r["visual_person_next_to_car"] for r in first.rows] == ["-1", "0"]


def test_zero_clip_trial_runs_without_semantic_features():
    from src.hybrid_search import rank_hybrid_search

    records = [{"image_id": "solo", "relative_path": "solo.jpg", "file_name": "solo.jpg",
                "split": "development", "detections": []}]
    result = rank_hybrid_search(records, None, None, hybrid_cfg={
        "weights": {"clip": 0.0, "class_confidence": 0.25, "spatial": 0.75},
    })
    assert result[0]["score"] == 0.0 and result[0]["clip_raw"] is result[0]["clip_norm"] is None
