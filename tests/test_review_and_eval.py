"""Unit and integration tests for Day16-DriveSearch Phase 4.1 review tool & Precision@K."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from src.evaluate_development import evaluate_development_precision
from src.review_app import REVIEW_FIELDNAMES, ReviewSessionStore, build_gradio_app


def _setup_synthetic_review_workspace(tmp_path: Path) -> tuple[Path, Path]:
    dev_dir = tmp_path / "data" / "development" / "images"
    dev_dir.mkdir(parents=True, exist_ok=True)
    res_dir = tmp_path / "results" / "development"
    res_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = tmp_path / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "relevance_guideline.md").write_text("# Guideline\n", encoding="utf-8")

    ids = ["img_a", "img_b", "img_c", "img_d", "img_e"]
    review_rows = []
    for idx, img_id in enumerate(ids, start=1):
        fname = f"{img_id}.jpg"
        Image.new("RGB", (64, 64), color=(10 * idx, 50, 100)).save(dev_dir / fname)
        review_rows.append(
            {
                "review_order": idx,
                "image_id": img_id,
                "file_name": fname,
                "relative_path": f"data/development/images/{fname}",
                "review_status": "PENDING_USER_REVIEW",
                "visual_person_present": "",
                "visual_car_present": "",
                "visual_person_next_to_car": "",
                "edge_case_type": "",
                "reviewer_notes": "",
            }
        )

    review_csv = eval_dir / "development_review.csv"
    with review_csv.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=REVIEW_FIELDNAMES)
        w.writeheader()
        w.writerows(review_rows)

    for method in ("v1", "v2", "v3", "v4"):
        rank_csv = res_dir / f"ranking_{method}.csv"
        with rank_csv.open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=["rank", "image_id", "score"])
            w.writeheader()
            for r_idx, img_id in enumerate(ids, start=1):
                w.writerow({"rank": r_idx, "image_id": img_id, "score": 1.0 - 0.1 * r_idx})

    cfg = {
        "experiment": {"name": "Day16-DriveSearch", "phase": 4.1, "top_k_values": [3, 5]},
        "paths": {
            "development_results_dir": "results/development",
            "development_review_csv": "evaluation/development_review.csv",
        },
    }
    cfg_path = tmp_path / "configs" / "search.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return review_csv, cfg_path


def test_review_store_autosave_resume_undo_and_blindness(tmp_path: Path) -> None:
    review_csv, _ = _setup_synthetic_review_workspace(tmp_path)
    store = ReviewSessionStore(review_csv_path=review_csv, project_root=tmp_path)

    assert store.first_pending_index() == 0
    nxt = store.apply_judgment(0, "positive", "clear adjacent pair")
    assert nxt == 1
    nxt = store.apply_judgment(1, "negative", "")
    assert nxt == 2

    # Simulate restarting tool: must resume at index 2 (first pending)
    restarted = ReviewSessionStore(review_csv_path=review_csv, project_root=tmp_path)
    assert restarted.first_pending_index() == 2
    stats = restarted.get_stats()
    assert stats["reviewed"] == 2 and stats["pending"] == 3 and stats["positive"] == 1 and stats["negative"] == 1

    # Blind view must not expose ranking/CLIP/YOLO fields
    _, header_md, stats_md, _, _ = restarted.format_view(2)
    combined = (header_md + stats_md).lower()
    assert "cosine" not in combined and "yolo" not in combined and "ranking" not in combined

    # Undo in original store reverts row 1 back to PENDING_USER_REVIEW
    undone_idx = store.undo(2)
    assert undone_idx == 1
    assert store.rows[1]["review_status"] == "PENDING_USER_REVIEW"


def test_review_store_blocks_candidate_images(tmp_path: Path) -> None:
    review_csv = tmp_path / "development_review.csv"
    with review_csv.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=REVIEW_FIELDNAMES)
        w.writeheader()
        w.writerow(
            {
                "review_order": 1,
                "image_id": "cand_1",
                "file_name": "cand_1.jpg",
                "relative_path": "data/candidate/images/cand_1.jpg",
                "review_status": "PENDING_USER_REVIEW",
                "visual_person_present": "",
                "visual_car_present": "",
                "visual_person_next_to_car": "",
                "edge_case_type": "",
                "reviewer_notes": "",
            }
        )
    with pytest.raises(PermissionError):
        ReviewSessionStore(review_csv_path=review_csv, project_root=tmp_path)


def test_evaluate_development_blocks_pending_and_uncertain_topk(tmp_path: Path) -> None:
    review_csv, cfg_path = _setup_synthetic_review_workspace(tmp_path)
    store = ReviewSessionStore(review_csv_path=review_csv, project_root=tmp_path)

    # Incomplete review -> blocked
    rep_incomplete = evaluate_development_precision(config_path=cfg_path, project_root=tmp_path)
    assert rep_incomplete["all_development_reviewed"] is False
    assert rep_incomplete["metrics"]["v1"]["P@3"]["status"] == "BLOCKED_INCOMPLETE_REVIEW"
    assert rep_incomplete["metrics"]["v1"]["P@3"]["precision"] is None

    # Complete all 5 with img_d (#4) marked Uncertain -> P@3 computes, P@5 blocks!
    store.apply_judgment(0, "positive")       # img_a -> +
    store.apply_judgment(1, "negative")       # img_b -> -
    store.apply_judgment(2, "outside_scope")  # img_c -> 0 (not positive)
    store.apply_judgment(3, "uncertain")      # img_d -> uncertain (-1)
    store.apply_judgment(4, "positive")       # img_e -> +

    rep_partial = evaluate_development_precision(config_path=cfg_path, project_root=tmp_path)
    assert rep_partial["all_development_reviewed"] is True
    assert rep_partial["metrics"]["v1"]["P@3"]["status"] == "COMPUTED"
    assert rep_partial["metrics"]["v1"]["P@3"]["precision"] == round(1 / 3, 4)
    assert rep_partial["metrics"]["v1"]["P@5"]["status"] == "BLOCKED_UNCERTAIN_IN_TOP_K"
    assert rep_partial["metrics"]["v1"]["P@5"]["precision"] is None
    assert rep_partial["metrics"]["v1"]["P@5"]["uncertain_top_k_ids"] == ["img_d"]

    # Resolve img_d to positive -> P@5 now computes cleanly (3 positives / 5 = 0.6)
    store.apply_judgment(3, "positive")
    rep_done = evaluate_development_precision(config_path=cfg_path, project_root=tmp_path)
    assert rep_done["metrics"]["v1"]["P@5"]["status"] == "COMPUTED"
    assert rep_done["metrics"]["v1"]["P@5"]["precision"] == 0.6


def test_real_gradio_app_builds_and_schema_valid() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    review_csv = repo_root / "evaluation" / "development_review.csv"
    if not review_csv.is_file():
        pytest.skip("development_review.csv not present")

    with review_csv.open("r", newline="", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    assert len(rows) == 40
    assert all(r["review_status"] in {"PENDING_USER_REVIEW", "REVIEWED"} for r in rows)
    assert all(r["relative_path"].startswith("data/development/images/") for r in rows)

    app = build_gradio_app(config_path="configs/search.yaml", project_root=repo_root)
    assert app is not None

    prov_path = repo_root / "results" / "provenance_audit.json"
    if prov_path.is_file():
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        assert prov["wikimedia_commons"]["all_100_verified"] is True
