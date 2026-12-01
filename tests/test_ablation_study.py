"""Regression checks for paired uncertainty, frozen inputs and illustrated case selection."""

import itertools
import json

import pytest

from src.ablation_study import (
    ROOT,
    comparisons,
    error_cases,
    load_study,
    negative_composition,
    paired_change,
    verify_receipt,
    write_csv,
)
from src.utils import compute_sha256


def test_paired_bounds_match_all_assignments_including_shared_uncertainty():
    labels = {
        "p": "positive",
        "q": "positive",
        "x": "uncertain",
        "y": "uncertain",
        "z": "uncertain",
        "o": "outside_scope",
        "n": "negative",
    }
    old = ["p", "x", "y", "o", "n"]
    new = ["p", "q", "x", "z", "o"]
    deltas, ratios = [], []
    for values in itertools.product((0, 1), repeat=3):
        assignment = {"p": 1, "q": 1, "o": 0, "n": 0, **dict(zip("xyz", values))}
        base, variant = (sum(assignment[i] for i in sl) for sl in (old, new))
        deltas.append(100 * (variant - base) / len(old))
        ratios.append(100 * (variant - base) / base)
    assert paired_change(old, new, labels) == {
        "delta_pp_min": min(deltas),
        "delta_pp_max": max(deltas),
        "relative_pct_min": round(min(ratios), 4),
        "relative_pct_max": round(max(ratios), 4),
    }
    same = paired_change(old, old[::-1], labels)
    assert set(same.values()) == {0}


@pytest.mark.parametrize("baseline", ["negative", "uncertain", "outside_scope"])
def test_relative_change_requires_nonzero_base(baseline):
    change = paired_change(["a"], ["b"], {"a": baseline, "b": "positive"})
    assert change["delta_pp_max"] == 100
    assert change["relative_pct_min"] is change["relative_pct_max"] is None


@pytest.mark.parametrize("old,new", [(["x"], ["p"]), (["x", "x"], ["x", "n"]), (["x"], ["x", "n"])])
def test_incomplete_or_invalid_slices_are_rejected(old, new):
    with pytest.raises(ValueError):
        paired_change(old, new, {"p": "pending", "x": "positive", "n": "negative"})


def test_confirmation_must_bind_reviewed_rows_and_file(tmp_path):
    history = tmp_path / "history"
    history.mkdir()
    path = tmp_path / "candidate_review.csv"
    raw = [
        {
            "image_id": i,
            "review_status": "PENDING_USER_REVIEW",
            "visual_person_next_to_car": "",
            "reviewer_notes": "",
        }
        for i in ("a", "b")
    ]
    initial = history / "candidate_review_initial_pending.csv"
    ai = history / "candidate_ai_review_initial.csv"
    write_csv(initial, raw)
    write_csv(ai, [{"image_id": "a", "relevance": "Positive"}])
    rows = [
        {
            **raw[0],
            "review_status": "REVIEWED",
            "visual_person_next_to_car": "1",
            "reviewer_notes": "HUMAN_VERIFIED | Reviewer: R | MSHV: 1 | confirmed",
        },
        raw[1],
    ]
    write_csv(path, rows)
    receipt = {
        "verification_status": "HUMAN_VERIFIED",
        "total_candidate_pool": 2,
        "confirmed_count": 1,
        "pending_non_pooled_count": 1,
        "reviewer_name": "R",
        "reviewer_id": "1",
        "confirmed_at_utc": "2026-11-30T14:00:00Z",
        "initial_candidate_review_sha256": compute_sha256(initial),
        "initial_candidate_ai_review_sha256": compute_sha256(ai),
        "final_candidate_review_sha256": compute_sha256(path),
    }
    (history / "human_confirmation_record.json").write_text(json.dumps(receipt))
    metrics = {"human_verification": receipt, "candidate_review_sha256": compute_sha256(path)}
    verify_receipt(path, metrics, rows, {"a"})
    with pytest.raises(ValueError):
        verify_receipt(path, metrics, rows, {"b"})
    write_csv(path, [rows[0], {**rows[1], "reviewer_notes": "HUMAN_VERIFIED"}])
    with pytest.raises(ValueError, match="confirmation"):
        verify_receipt(path, metrics, rows, {"a"})


def test_real_phase5_artifacts_match_locked_rankings_and_reviews(tmp_path):
    if not (ROOT / "evaluation/private/history/human_confirmation_record.json").is_file():
        pytest.skip("Private Phase 4.4 receipt unavailable.")
    _, _, ranks, reviews, labels, sources, cells, slices = load_study(ROOT)
    changes = comparisons(cells, slices, labels)
    assert len(changes) == 135
    gains = [
        r
        for r in changes
        if r["contrast"] == "A" and r["domain"] == "Combined" and r["to_split"] == "candidate"
    ]
    assert [r["delta_pp_min"] for r in gains] == [0, 10, 15]
    assert [r["delta_pp_max"] for r in gains] == [0, 10, 15]
    activation = next(
        r for r in changes if r["contrast"] == "F" and r["from_method"] == "prompt_4" and r["k"] == 10
    )
    assert activation["delta_pp_min"] == activation["delta_pp_max"] == 10
    assert all(r["from_split"] == r["to_split"] == "development" for r in changes if r["contrast"] == "F")
    cases = error_cases(ranks, reviews, labels, sources)
    for name, rows in (("ablation_summary.csv", changes), ("error_analysis.csv", cases)):
        write_csv(tmp_path / name, rows)
        assert (tmp_path / name).read_bytes() == (ROOT / "results/ablation" / name).read_bytes()
    counts = negative_composition(ranks["candidate"], reviews["candidate"], labels["candidate"])
    assert counts["v1"] == {"Both visible": 8}
    for method, breakdown in counts.items():
        assert sum(breakdown.values()) == cells["candidate", "Combined", method, 20]["negative"]
