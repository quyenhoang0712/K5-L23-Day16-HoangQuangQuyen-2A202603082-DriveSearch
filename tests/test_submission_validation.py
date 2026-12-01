"""Tests for Day16 Topic B submission generator and validator."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from src.validate_submission import validate_submission_b

ROOT = Path(__file__).resolve().parents[1]


def test_real_submission_b_passes_validation() -> None:
    report = validate_submission_b(project_root=ROOT)
    assert report["passed"] is True, f"Submission validation failed: {report['errors']}"
    assert report["schema"] == "day16-codex-v1"
    assert report["track"] == "B"
    assert report["group_id"] == "03082"
    assert report["status"] == "completed"
    assert report["baseline_seed"] is None
    assert report["proposed_seed"] is None
    assert report["headings_matched"] == 6
    assert report["manifest_counts"] == {"dev": 40, "pool": 160}
    assert report["evidence_rows"] == 40
    assert report["missing_requirements"] == []
    assert report["errors"] == []
    assert report["precision_at_20"]["baseline_positives"] == 12
    assert report["precision_at_20"]["baseline_p20"] == 0.60
    assert report["precision_at_20"]["proposed_positives"] == 15
    assert report["precision_at_20"]["proposed_p20"] == 0.75


def test_submission_validator_rejects_inconsistent_verified_label(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "B", tmp_path / "B")
    shutil.copytree(ROOT / "data/metadata", tmp_path / "data/metadata")
    shutil.copytree(ROOT / "results/candidate", tmp_path / "results/candidate")

    sel_path = tmp_path / "B/evidence/selected.csv"
    with sel_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        cols = list(rows[0].keys())
    rows[0]["verified"] = "false" if rows[0]["verified"] == "true" else "true"
    with sel_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    rep = validate_submission_b(project_root=tmp_path)
    assert rep["passed"] is False
    assert any("mismatch" in e.lower() or "inconsistent" in e.lower() for e in rep["errors"])


def test_submission_validator_requires_null_method_seeds_and_all_headings(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "B", tmp_path / "B")
    shutil.copytree(ROOT / "data/metadata", tmp_path / "data/metadata")
    shutil.copytree(ROOT / "results/candidate", tmp_path / "results/candidate")

    sub_path = tmp_path / "B/submission.json"
    sub = json.loads(sub_path.read_text(encoding="utf-8"))
    sub["protocol"]["baseline"]["seed"] = 82
    sub_path.write_text(json.dumps(sub, indent=2), encoding="utf-8")

    b_readme = tmp_path / "B/README.md"
    b_readme.write_text(
        b_readme.read_text(encoding="utf-8").replace("## 6. Demo và đóng góp", "## Removed Heading"),
        encoding="utf-8",
    )

    rep = validate_submission_b(project_root=tmp_path)
    assert rep["passed"] is False
    assert any("null" in e.lower() for e in rep["errors"])
    assert any("Demo và đóng góp" in e for e in rep["errors"])
