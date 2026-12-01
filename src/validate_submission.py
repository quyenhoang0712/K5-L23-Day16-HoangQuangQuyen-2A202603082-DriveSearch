"""Validate Day16 Topic B submission folder (`B/`) against official university schema and repository artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from src.prepare_submission_b import MANIFEST_COLUMNS, SELECTED_COLUMNS

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_REPORT_TOPICS = [
    "Vấn đề và nghiên cứu",
    "Dữ liệu và quyền sử dụng",
    "Cài đặt và chạy lại",
    "Đối chứng và kết quả",
    "Phân tích lỗi và bước tiếp theo",
    "Demo và đóng góp",
]

VALID_RIGHTS_STATUS = {"allowed", "review", "blocked"}
VALID_SHARE_ALLOWED = {"yes", "no", "review"}
VALID_ROLES = {"train", "dev", "pool", "test", "excluded"}


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        cols = list(reader.fieldnames or [])
        return cols, list(reader)


def _match_report_headings(readme_text: str) -> tuple[list[str], list[str]]:
    """Match numbered (`## 1. ...`) or unnumbered (`### ...`) Markdown headings cleanly."""
    matched: list[str] = []
    missing: list[str] = []
    for topic in REQUIRED_REPORT_TOPICS:
        pattern = re.compile(rf"(?m)^#{{2,3}}\s+(?:\d+\.\s*)?{re.escape(topic)}\s*$")
        if pattern.search(readme_text):
            matched.append(topic)
        else:
            missing.append(topic)
    return matched, missing


def validate_submission_b(project_root: Path | None = None) -> dict[str, Any]:
    """Validate `B/` schema, manifest integrity, Top-20 evidence parity, and demo readiness."""
    root = (project_root or ROOT).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    missing_requirements: list[str] = []

    b_dir = root / "B"
    readme_path = b_dir / "README.md"
    sub_path = b_dir / "submission.json"
    manifest_path = b_dir / "data_manifest.csv"
    selected_path = b_dir / "evidence/selected.csv"

    for req in (readme_path, sub_path, manifest_path, selected_path):
        if not req.is_file():
            errors.append(f"Missing required submission file: {req.relative_to(root)}")

    if errors:
        return {"passed": False, "errors": errors, "warnings": warnings}

    # 1. Check B/README.md preserves all 6 report sections (numbered or unnumbered) & group_id
    readme_text = readme_path.read_text(encoding="utf-8")
    matched_headings, missing_headings = _match_report_headings(readme_text)
    for topic in missing_headings:
        errors.append(f"Missing required report section heading in B/README.md: {topic}")

    if "evidence/selected.csv" not in readme_text:
        errors.append("B/README.md must reference evidence/selected.csv")

    # 2. Check B/submission.json
    sub = json.loads(sub_path.read_text(encoding="utf-8"))
    if sub.get("schema") != "day16-codex-v1":
        errors.append(f"Unexpected schema in B/submission.json: {sub.get('schema')!r}")
    if sub.get("track") != "B":
        errors.append(f"Unexpected track in B/submission.json: {sub.get('track')!r}")
    if sub.get("status") not in {"draft", "partial", "completed"}:
        errors.append(f"Invalid status in B/submission.json: {sub.get('status')!r}")

    group_id = str(sub.get("group_id", "")).strip()
    if not group_id:
        missing_requirements.append("B/submission.json: group_id is empty")
        errors.append("Missing group_id in B/submission.json")
    else:
        group_pattern = re.compile(rf"\*\*Mã nhóm:\*\*\s*{re.escape(group_id)}\b")
        if not group_pattern.search(readme_text):
            errors.append(f"B/README.md group_id does not match B/submission.json ({group_id!r})")

    proto = sub.get("protocol", {})
    if proto.get("k") != 20:
        errors.append(f"Expected protocol.k == 20, got {proto.get('k')!r}")
    if proto.get("evaluation_unit") != "image":
        errors.append(f"Expected evaluation_unit == 'image', got {proto.get('evaluation_unit')!r}")

    baseline_seed = proto.get("baseline", {}).get("seed", "__MISSING__")
    proposed_seed = proto.get("proposed", {}).get("seed", "__MISSING__")
    if baseline_seed is not None or proposed_seed is not None:
        errors.append(
            "Expected baseline.seed and proposed.seed to be null for deterministic ranking methods, "
            f"got baseline={baseline_seed!r}, proposed={proposed_seed!r}"
        )

    split_rule = str(proto.get("split_rule", ""))
    if "82" not in split_rule:
        errors.append("Dataset split seed 82 must be preserved in protocol.split_rule")

    for req_key in ("pool", "split_rule", "verification_rule", "scenario"):
        if not str(proto.get(req_key, "")).strip():
            errors.append(f"Empty protocol field in B/submission.json: {req_key}")

    # Check whether actual UI demo screenshots are saved on disk
    screenshot_dirs = [b_dir / "evidence/screenshots", root / "results/web_demo/screenshots"]
    demo_screenshots = [
        p
        for sdir in screenshot_dirs
        if sdir.is_dir()
        for p in sdir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    ]
    if not demo_screenshots:
        missing_requirements.append("Real Web Demo screenshots not yet captured (results/web_demo/screenshots/)")
        warnings.append("Real Web Demo screenshots are not present yet; status='partial' is expected.")
        if sub.get("status") == "completed":
            errors.append("submission.json cannot claim status='completed' without demo screenshots on disk.")

    # 3. Check B/data_manifest.csv against schema and project metadata
    man_cols, man_rows = _read_csv(manifest_path)
    if man_cols != MANIFEST_COLUMNS:
        errors.append(f"B/data_manifest.csv header mismatch: {man_cols} != {MANIFEST_COLUMNS}")

    sample_ids = [r["sample_id"] for r in man_rows]
    if len(sample_ids) != len(set(sample_ids)):
        errors.append("Duplicate sample_id entries in B/data_manifest.csv")

    role_counts: dict[str, int] = {}
    groups_by_role: dict[str, set[str]] = {}
    man_by_id: dict[str, dict[str, str]] = {}
    for r in man_rows:
        sid = r["sample_id"]
        man_by_id[sid] = r
        role = r["role"]
        role_counts[role] = role_counts.get(role, 0) + 1
        groups_by_role.setdefault(role, set()).add(r["group_id"])

        if r["rights_status"] not in VALID_RIGHTS_STATUS:
            errors.append(f"Invalid rights_status {r['rights_status']!r} for {sid}")
        if r["share_allowed"] not in VALID_SHARE_ALLOWED:
            errors.append(f"Invalid share_allowed {r['share_allowed']!r} for {sid}")
        if role not in VALID_ROLES:
            errors.append(f"Invalid role {role!r} for {sid}")
        if not r["checksum"].startswith("sha256:") or len(r["checksum"]) != 71:
            errors.append(f"Invalid sha256 checksum format for {sid}: {r['checksum']!r}")
        if not r["group_id"].strip():
            errors.append(f"Empty group_id in B/data_manifest.csv for {sid}")

    if role_counts.get("dev") != 40 or role_counts.get("pool") != 160 or len(man_rows) != 200:
        errors.append(f"Expected 40 dev and 160 pool rows (total 200), got {role_counts}")

    group_overlap = groups_by_role.get("dev", set()) & groups_by_role.get("pool", set())
    if group_overlap:
        errors.append(f"Group ID overlap between dev and pool: {sorted(group_overlap)}")

    _, proj_man_rows = _read_csv(root / "data/metadata/manifest.csv")
    proj_by_id = {r["image_id"]: r for r in proj_man_rows}
    if set(man_by_id) != set(proj_by_id):
        errors.append("sample_id set in B/data_manifest.csv does not match data/metadata/manifest.csv")
    else:
        for sid, row in man_by_id.items():
            if row["checksum"] != f"sha256:{proj_by_id[sid]['sha256']}":
                errors.append(f"Checksum mismatch vs project manifest for {sid}")

    # 4. Check B/evidence/selected.csv
    sel_cols, sel_rows = _read_csv(selected_path)
    if sel_cols != SELECTED_COLUMNS:
        errors.append(f"B/evidence/selected.csv header mismatch: {sel_cols} != {SELECTED_COLUMNS}")

    by_method: dict[str, list[dict[str, str]]] = {}
    for row in sel_rows:
        by_method.setdefault(row["method"], []).append(row)

    if set(by_method.keys()) != {"baseline", "proposed"}:
        errors.append(f"Expected methods {{baseline, proposed}}, got {set(by_method.keys())}")

    expected_rank_csv = {"baseline": "ranking_v1.csv", "proposed": "ranking_hybrid_1.csv"}
    seen_verified_by_id: dict[str, str] = {}
    precision_counts: dict[str, int] = {}

    for method_key, csv_name in expected_rank_csv.items():
        m_rows = by_method.get(method_key, [])
        if len(m_rows) != 20:
            errors.append(f"Expected 20 rows for {method_key}, got {len(m_rows)}")
            continue
        _, top_rank_rows = _read_csv(root / "results/candidate" / csv_name)
        expected_ids = [r["image_id"] for r in top_rank_rows[:20]]
        actual_ids = [r["sample_id"] for r in m_rows]
        if actual_ids != expected_ids:
            errors.append(f"{method_key} Top-20 sample_ids do not match results/candidate/{csv_name}")

        positives = 0
        for idx, row in enumerate(m_rows, start=1):
            if row["rank"] != str(idx):
                errors.append(f"Non-sequential rank for {method_key}: expected {idx}, got {row['rank']!r}")
            sid = row["sample_id"]
            if sid not in man_by_id or man_by_id[sid]["role"] != "pool":
                errors.append(f"{method_key} sample {sid} missing from B/data_manifest.csv with role='pool'")
            v = row["verified"]
            if v not in {"true", "false"}:
                errors.append(f"Invalid verified flag {v!r} for {method_key}/{sid}")
            else:
                if v == "true":
                    positives += 1
                prev = seen_verified_by_id.setdefault(sid, v)
                if prev != v:
                    errors.append(f"Inconsistent verified flag for shared sample {sid}")

            refs = [p.strip() for p in row["reference"].split("|") if p.strip()]
            if not refs:
                errors.append(f"Missing reference for {method_key}/{sid}")
            for ref in refs:
                if "private" in ref or ref.startswith("/"):
                    errors.append(f"Disallowed reference path {ref!r} for {method_key}/{sid}")
                elif not (root / ref).exists():
                    errors.append(f"Referenced artifact does not exist: {ref}")

        precision_counts[method_key] = positives

    # Verify against official candidate_metrics.json (K=20)
    cand_metrics = json.loads((root / "results/candidate/candidate_metrics.json").read_text(encoding="utf-8"))
    v1_p20 = cand_metrics["domains"]["Combined"]["methods"]["v1"]["metrics"]["P@20"]
    h1_p20 = cand_metrics["domains"]["Combined"]["methods"]["hybrid_1"]["metrics"]["P@20"]
    if precision_counts.get("baseline") != v1_p20["positives"]:
        errors.append(f"Baseline positives mismatch: {precision_counts.get('baseline')} != {v1_p20['positives']}")
    if precision_counts.get("proposed") != h1_p20["positives"]:
        errors.append(f"Proposed positives mismatch: {precision_counts.get('proposed')} != {h1_p20['positives']}")

    # Verify against local private candidate_review.csv if present
    priv_csv = root / "evaluation/private/candidate_review.csv"
    if priv_csv.is_file():
        _, priv_rows = _read_csv(priv_csv)
        priv_by_id = {r["image_id"]: r for r in priv_rows}
        for sid, v in seen_verified_by_id.items():
            rec = priv_by_id.get(sid)
            if not rec or rec["review_status"] != "REVIEWED":
                errors.append(f"Sample {sid} in B/evidence/selected.csv lacks confirmed REVIEWED status")
            else:
                expected_v = "true" if rec["visual_person_next_to_car"] == "1" else "false"
                if v != expected_v:
                    errors.append(f"Sample {sid} verified={v} mismatches local ground truth {expected_v}")

    return {
        "passed": len(errors) == 0,
        "schema": sub.get("schema"),
        "track": sub.get("track"),
        "group_id": group_id,
        "status": sub.get("status"),
        "baseline_seed": baseline_seed,
        "proposed_seed": proposed_seed,
        "headings_matched": len(matched_headings),
        "manifest_counts": role_counts,
        "evidence_rows": len(sel_rows),
        "demo_screenshots_count": len(demo_screenshots),
        "precision_at_20": {
            "baseline_positives": precision_counts.get("baseline"),
            "baseline_p20": (precision_counts.get("baseline", 0) / 20),
            "proposed_positives": precision_counts.get("proposed"),
            "proposed_p20": (precision_counts.get("proposed", 0) / 20),
        },
        "missing_requirements": missing_requirements,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Day16 Topic B submission directory B/.")
    parser.parse_args()
    report = validate_submission_b(project_root=ROOT)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
