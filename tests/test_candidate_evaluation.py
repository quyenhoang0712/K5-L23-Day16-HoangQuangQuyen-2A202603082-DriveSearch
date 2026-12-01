"""Unit and integration tests for Phase 4.4 parameter lock, blind candidate review, and evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from src.candidate_evaluation import (
    CANDIDATE_METHOD_ORDER,
    candidate_precision_at_k,
    evaluate_candidate_precision,
    load_verified_parameter_lock,
    run_candidate_ranking,
)
from src.review_app import REVIEW_FIELDNAMES, ReviewSessionStore, build_gradio_app
from src.utils import load_config
from src.validate_candidate import run_candidate_validation

ROOT = Path(__file__).resolve().parents[1]


def test_candidate_gates_require_confirmed_parameter_lock(tmp_path: Path) -> None:
    unlocked_lock = tmp_path / "parameter_lock.json"
    unlocked_lock.write_text(json.dumps({"parameters_locked": False, "status": "DRAFT"}))
    with pytest.raises(PermissionError):
        load_verified_parameter_lock(unlocked_lock)

    rev_csv = tmp_path / "candidate_review.csv"
    with rev_csv.open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, fieldnames=REVIEW_FIELDNAMES)
        writer.writeheader()
        writer.writerow(
            {
                "review_order": 1,
                "image_id": "cand_1",
                "file_name": "cand_1.jpg",
                "relative_path": "data/candidate/images/cand_1.jpg",
                "review_status": "PENDING_USER_REVIEW",
            }
        )
    with pytest.raises(PermissionError):
        ReviewSessionStore(rev_csv, tmp_path, allowed_split="candidate", parameter_lock_path=None)
    with pytest.raises(PermissionError):
        ReviewSessionStore(rev_csv, tmp_path, allowed_split="candidate", parameter_lock_path=unlocked_lock)

    with pytest.raises(PermissionError):
        run_candidate_ranking("configs/search_locked.yaml", project_root=ROOT, confirm_params_locked=False)


def test_candidate_precision_at_k_no_fake_scores_and_strict_bounds() -> None:
    ids = ["a", "b", "c", "d", "e"]
    sources = {i: ("BDD100K" if idx % 2 == 0 else "Wikimedia Commons") for idx, i in enumerate(ids)}

    # Any pending in Top-K blocks completely with zero fabricated bounds/precision
    labels_pending = {"a": "positive", "b": "negative", "c": "pending", "d": "positive", "e": "positive"}
    m_pending = candidate_precision_at_k(ids, labels_pending, sources, k=5)
    assert m_pending["status"] == "BLOCKED_INCOMPLETE_TOP_K_REVIEW"
    assert m_pending["precision"] is None
    assert m_pending["lower_bound"] is None
    assert m_pending["upper_bound"] is None
    assert m_pending["pending_top_k_ids"] == ["c"]

    # Outside scope stays in denominator K; Uncertain prevents single precision score without fabricating
    labels_uncertain = {"a": "positive", "b": "outside_scope", "c": "uncertain", "d": "negative", "e": "positive"}
    m_unc = candidate_precision_at_k(ids, labels_uncertain, sources, k=5)
    assert m_unc["status"] == "BLOCKED_UNCERTAIN_IN_TOP_K"
    assert m_unc["precision"] is None
    assert m_unc["positives"] == 2 and m_unc["outside_scope"] == 1 and m_unc["uncertain"] == 1
    assert m_unc["lower_bound"] == 0.4 and m_unc["upper_bound"] == 0.6

    # Exact precision computes once uncertain==0 and pending==0 inside Top-K
    labels_done = {"a": "positive", "b": "outside_scope", "c": "negative", "d": "negative", "e": "positive"}
    m_done = candidate_precision_at_k(ids, labels_done, sources, k=5)
    assert m_done["status"] == "COMPUTED"
    assert m_done["precision"] == 0.4


def test_candidate_review_store_pool_modes_preserve_decisions(tmp_path: Path) -> None:
    cand_dir = tmp_path / "data" / "candidate" / "images"
    cand_dir.mkdir(parents=True, exist_ok=True)
    lock_path = tmp_path / "parameter_lock.json"
    lock_path.write_text(
        json.dumps({"parameters_locked": True, "status": "LOCKED_FOR_CANDIDATE_EVALUATION"}),
        encoding="utf-8",
    )

    rev_csv = tmp_path / "candidate_review.csv"
    rows = []
    for i, img_id in enumerate(("c1", "c2", "c3", "c4"), start=1):
        fname = f"{img_id}.jpg"
        Image.new("RGB", (32, 32), color=(i * 40, 20, 20)).save(cand_dir / fname)
        rows.append(
            {
                "review_order": i,
                "image_id": img_id,
                "file_name": fname,
                "relative_path": f"data/candidate/images/{fname}",
                "review_status": "PENDING_USER_REVIEW",
                "visual_person_present": "",
                "visual_car_present": "",
                "visual_person_next_to_car": "",
                "edge_case_type": "",
                "reviewer_notes": "",
            }
        )
    with rev_csv.open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, fieldnames=REVIEW_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    store = ReviewSessionStore(rev_csv, tmp_path, allowed_split="candidate", parameter_lock_path=lock_path)
    pool_b1 = {"c2", "c4"}
    pool_b2 = {"c1", "c2", "c4"}

    assert store.visible_indices(False, pool_ids=pool_b1) == [1, 3]
    assert store.first_pending_index(pool_ids=pool_b1) == 1
    store.apply_judgment(1, "positive", "adjacent pair")
    assert store.first_pending_index(pool_ids=pool_b1) == 3

    restarted = ReviewSessionStore(rev_csv, tmp_path, allowed_split="candidate", parameter_lock_path=lock_path)
    assert restarted.get_stats(pool_ids=pool_b1)["reviewed"] == 1
    assert restarted.get_stats(pool_ids=pool_b2)["reviewed"] == 1
    assert restarted.get_stats(pool_ids=None)["total"] == 4
    _, header_md, stats_md, _, _ = restarted.format_view(3, pool_ids=pool_b1, mode_note="Pooled Top-K only")
    combined = (header_md + stats_md).lower()
    assert "yolo" not in combined and "ranking" not in combined and "score" not in combined


def test_real_phase44_locked_candidate_artifacts_if_present() -> None:
    lock_path = ROOT / "results/optimization/parameter_lock.json"
    summary_path = ROOT / "results/candidate/ranking_summary.json"
    if not lock_path.is_file() or not summary_path.is_file():
        pytest.skip("Phase 4.4 candidate artifacts not yet generated.")

    cfg = load_config(ROOT / "configs/search_locked.yaml")
    assert cfg["queries"]["original_prompt"] != cfg["queries"]["optimized_prompt"]
    assert cfg["v4_original_search"]["weights"] == {"clip": 0.45, "class_confidence": 0.20, "spatial": 0.35}
    assert cfg["hybrid_1_search"]["weights"] == {"clip": 0.0, "class_confidence": 0.25, "spatial": 0.75}

    report = run_candidate_validation("configs/search_locked.yaml", project_root=ROOT)
    assert report["passed"] is True, f"Candidate validation failed: {report['errors']}"
    assert report["candidate_count"] == 160
    assert report["candidate_source_counts"] == {"BDD100K": 80, "Wikimedia Commons": 80}
    assert report["reproducibility_verified"] is True
    assert report["candidate_review_verified"] is True
    assert report["development_review_preserved"] is True
    assert set(report["methods"].keys()) == set(CANDIDATE_METHOD_ORDER)

    eval_rep = evaluate_candidate_precision("configs/search_locked.yaml", project_root=ROOT)
    assert set(eval_rep["domains"].keys()) == {"Combined", "BDD100K", "Wikimedia Commons"}
    if eval_rep["pooled_top20_status"]["full_160_reviewed"] < 160:
        assert eval_rep["recall_and_map_status"] == "PROHIBITED_WITHOUT_FULL_160_GROUND_TRUTH"
    if eval_rep["evaluation_scope"] != "INCOMPLETE_REVIEW":
        assert eval_rep["evaluation_scope"] == "POOLED_TOP_20_CROSS_DOMAIN"
        hv = eval_rep.get("human_verification", {})
        assert hv.get("verification_status") == "HUMAN_VERIFIED"
        assert hv.get("reviewer_id") == "2A202603082"
        assert (ROOT / "evaluation/private/history/human_confirmation_record.json").exists()

    app = build_gradio_app("configs/search_locked.yaml", project_root=ROOT, mode="candidate")
    assert app is not None
    radios = [c for c in app.blocks.values() if c.__class__.__name__ == "Radio"]
    assert any("Mode B2" in str(getattr(r, "value", "")) and "89" in str(getattr(r, "value", "")) for r in radios)

    ai_csv = ROOT / "evaluation/private/candidate_ai_review.csv"
    ai_metrics_path = ROOT / "results/candidate/ai_assisted_metrics.json"
    ver_queue_path = ROOT / "results/candidate/verification_queue.json"
    if ai_csv.is_file() and ai_metrics_path.is_file() and ver_queue_path.is_file():
        with ai_csv.open("r", newline="", encoding="utf-8") as h:
            ai_rows = list(csv.DictReader(h))
        assert len(ai_rows) == 89
        assert all(r["reviewer_type"] == "VERIFIED" for r in ai_rows)
        assert all(r["relevance"] != "PENDING" for r in ai_rows)
        ai_rep = json.loads(ai_metrics_path.read_text(encoding="utf-8"))
        assert ai_rep["is_official_human_review"] is False
        assert ai_rep["pooled_b2_counts"]["total_mode_b2"] == 89
        ver_queue = json.loads(ver_queue_path.read_text(encoding="utf-8"))
        assert len(ver_queue) == 29
        assert any("Quick AI Verification" in str(getattr(c, "label", "")) for c in app.blocks.values())
