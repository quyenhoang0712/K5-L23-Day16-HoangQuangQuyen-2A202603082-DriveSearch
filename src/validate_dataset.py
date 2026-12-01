"""Generalized dataset validation script for Day16-DriveSearch.

Supports multi-source traffic datasets (e.g. BDD100K + Wikimedia Commons) as
well as COCO configurations without hardcoding COCO-specific IDs or paths.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils import (
    PROHIBITED_PUBLIC_COLUMNS,
    compute_sha256,
    load_config,
    phash_hamming_distance,
    resolve_path,
    verify_and_hash_image,
)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required metadata CSV not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def run_validation(
    config_path: str | Path,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Run all dataset validation gates and return a structured report."""
    root = project_root or Path(__file__).resolve().parent.parent
    config = load_config(resolve_path(root, config_path))

    errors: list[str] = []
    warnings: list[str] = []

    manifest_path = resolve_path(root, config["paths"]["manifest_csv"])
    sources_path = resolve_path(root, config["paths"]["sources_csv"])
    licenses_path = resolve_path(root, config["paths"]["licenses_csv"])
    split_manifest_path = resolve_path(root, config["paths"]["split_manifest_csv"])
    duplicate_report_path = resolve_path(root, config["paths"]["duplicate_report_csv"])

    quarantine_key = "quarantine_manifest_csv" if "quarantine_manifest_csv" in config["paths"] else "hold_manifest_csv"
    quarantine_manifest_path = resolve_path(root, config["paths"].get(quarantine_key, "data/metadata/quarantine_manifest.csv"))

    manifest_cols, manifest_rows = _read_csv(manifest_path)
    sources_cols, sources_rows = _read_csv(sources_path)
    licenses_cols, licenses_rows = _read_csv(licenses_path)
    split_cols, split_rows = _read_csv(split_manifest_path)
    dup_cols, dup_rows = _read_csv(duplicate_report_path)
    quar_cols, quar_rows = _read_csv(quarantine_manifest_path) if quarantine_manifest_path.is_file() else ([], [])

    # 1. Image counts & split check
    target_total = int(config["dataset"]["target_total_images"])
    target_dev = int(config["dataset"]["splits"]["development"])
    target_cand = int(config["dataset"]["splits"]["candidate"])
    allow_below_target = bool(config["dataset"].get("allow_below_target_total", False))
    target_dev_ratio = float(config["dataset"].get("split_ratio_development", 0.20))

    dev_rows = [r for r in manifest_rows if r["split"] == "development"]
    cand_rows = [r for r in manifest_rows if r["split"] == "candidate"]
    actual_total = len(manifest_rows)
    actual_dev = len(dev_rows)
    actual_cand = len(cand_rows)
    actual_dev_ratio = (actual_dev / actual_total) if actual_total > 0 else 0.0

    counts_match_target = (
        actual_total == target_total and actual_dev == target_dev and actual_cand == target_cand
    )
    ratio_ok = abs(actual_dev_ratio - target_dev_ratio) <= 0.025 if actual_total > 0 else False

    if allow_below_target:
        if actual_total <= 0 or actual_total > target_total:
            errors.append(f"Invalid actual_total={actual_total}; must be in [1, {target_total}]")
        if actual_dev + actual_cand != actual_total:
            errors.append("Split counts do not sum to actual_total")
        if not ratio_ok:
            errors.append(f"Split ratio {actual_dev_ratio:.4f} deviates from target {target_dev_ratio:.4f}")
    elif not counts_match_target:
        errors.append(
            f"Count mismatch: expected total={target_total} (dev={target_dev}, cand={target_cand}), "
            f"got total={actual_total} (dev={actual_dev}, cand={actual_cand})"
        )

    # 2. Source-aware license & attribution compliance check (no COCO hardcoding)
    lic_cfg = config["licensing"]
    allowed_prefixes = [str(p).lower() for p in lic_cfg.get("allowed_license_prefixes", [])]
    allowed_statuses = set(lic_cfg.get("allowed_attribution_statuses", []))
    require_verified_attr = bool(lic_cfg.get("require_verified_attribution", True))

    license_errors: list[str] = []
    unverified_attr_ids: list[str] = []
    licenses_by_id = {str(r["image_id"]): r for r in licenses_rows}

    for row in manifest_rows:
        img_id = str(row["image_id"])
        lic_short = str(row.get("license_short", "")).strip()
        if not lic_short or lic_short.lower() in ("unknown", "none", "no known copyright restrictions"):
            license_errors.append(f"Image {img_id} has unknown/invalid license_short={lic_short!r}")
        elif allowed_prefixes and not any(lic_short.lower().startswith(pref) for pref in allowed_prefixes):
            license_errors.append(f"Image {img_id} license_short={lic_short!r} not in allowed prefixes")

        lic_row = licenses_by_id.get(img_id)
        if not lic_row:
            license_errors.append(f"Image {img_id} missing from licenses.csv")
        else:
            if not lic_row["license_url"].strip() or not lic_row["usage_terms"].strip():
                license_errors.append(f"Image {img_id} missing license_url or usage_terms")
            if not lic_row["author_name"].strip():
                license_errors.append(f"Image {img_id} missing author_name")
            if require_verified_attr and allowed_statuses and lic_row["attribution_status"] not in allowed_statuses:
                unverified_attr_ids.append(img_id)

    if unverified_attr_ids:
        license_errors.append(
            f"{len(unverified_attr_ids)} active images lack verified attribution: {unverified_attr_ids[:10]}"
        )
    errors.extend(license_errors)

    # 3 & 6. Pillow image integrity + manifest-to-disk consistency
    hash_size = int(config["deduplication"]["phash_hash_size"])
    phash_threshold = int(config["deduplication"]["phash_max_hamming_distance"])

    dev_dir = resolve_path(root, config["paths"]["development_images_dir"])
    cand_dir = resolve_path(root, config["paths"]["candidate_images_dir"])
    disk_dev_files = {p.name for p in dev_dir.iterdir() if p.is_file() and p.name != ".gitkeep"} if dev_dir.is_dir() else set()
    disk_cand_files = {p.name for p in cand_dir.iterdir() if p.is_file() and p.name != ".gitkeep"} if cand_dir.is_dir() else set()

    expected_dev_files = {r["file_name"] for r in dev_rows}
    expected_cand_files = {r["file_name"] for r in cand_rows}

    if disk_dev_files != expected_dev_files:
        errors.append(
            f"Development directory mismatch: extra={sorted(disk_dev_files - expected_dev_files)}, "
            f"missing={sorted(expected_dev_files - disk_dev_files)}"
        )
    if disk_cand_files != expected_cand_files:
        errors.append(
            f"Candidate directory mismatch: extra={sorted(disk_cand_files - expected_cand_files)}, "
            f"missing={sorted(expected_cand_files - disk_cand_files)}"
        )

    corrupted_images: list[str] = []
    manifest_mismatches: list[str] = []
    recomputed: dict[str, dict[str, Any]] = {}

    for row in manifest_rows:
        img_id = str(row["image_id"])
        abs_path = root / row["relative_path"]
        try:
            info = verify_and_hash_image(abs_path, hash_size=hash_size)
        except Exception as exc:
            corrupted_images.append(f"Image {img_id} ({row['relative_path']}): {exc}")
            continue

        recomputed[img_id] = {"split": row["split"], "file_name": row["file_name"], "info": info}
        if info.width != int(row["width"]) or info.height != int(row["height"]):
            manifest_mismatches.append(f"Image {img_id} dimension mismatch")
        if info.file_size_bytes != int(row["file_size_bytes"]):
            manifest_mismatches.append(f"Image {img_id} file_size_bytes mismatch")
        if info.sha256 != row["sha256"]:
            manifest_mismatches.append(f"Image {img_id} sha256 mismatch")
        if info.phash != row["phash"]:
            manifest_mismatches.append(f"Image {img_id} phash mismatch")

    errors.extend(corrupted_images)
    errors.extend(manifest_mismatches)

    # Cross-CSV identity consistency & quarantine disjoint check
    manifest_ids = {str(r["image_id"]) for r in manifest_rows}
    sources_ids = {str(r["image_id"]) for r in sources_rows}
    licenses_ids = {str(r["image_id"]) for r in licenses_rows}
    split_ids = {str(r["image_id"]) for r in split_rows}
    quar_ids = {str(r["image_id"]) for r in quar_rows}

    if not (manifest_ids == sources_ids == licenses_ids == split_ids):
        errors.append("CSV image_id sets do not match across manifest, sources, licenses, and split_manifest")

    quar_overlap = manifest_ids & quar_ids
    if quar_overlap:
        errors.append(f"Quarantined image IDs overlap active dataset: {sorted(quar_overlap)}")

    for qrow in quar_rows:
        qpath_rel = qrow.get("quarantine_path") or qrow.get("hold_path") or ""
        if qpath_rel and not (root / qpath_rel).is_file():
            errors.append(f"Quarantined image missing on disk: {qpath_rel}")

    # 4. Duplicate & near-duplicate check + cross-split video/series group leakage check
    sha_to_ids: dict[str, list[str]] = {}
    for img_id, item in recomputed.items():
        sha_to_ids.setdefault(item["info"].sha256, []).append(img_id)
    exact_collisions = {sha: ids for sha, ids in sha_to_ids.items() if len(ids) > 1}
    if exact_collisions:
        errors.append(f"Exact SHA-256 duplicate collisions found: {exact_collisions}")

    items_list = list(recomputed.items())
    intra_near_dups: list[dict[str, Any]] = []
    cross_near_dups: list[dict[str, Any]] = []
    min_intra_dist: int | None = None
    min_cross_dist: int | None = None

    for i in range(len(items_list)):
        id_a, data_a = items_list[i]
        for j in range(i + 1, len(items_list)):
            id_b, data_b = items_list[j]
            dist = phash_hamming_distance(data_a["info"].phash, data_b["info"].phash)
            is_cross = data_a["split"] != data_b["split"]
            if is_cross:
                min_cross_dist = dist if min_cross_dist is None else min(min_cross_dist, dist)
                if dist <= phash_threshold:
                    cross_near_dups.append({"id_a": id_a, "id_b": id_b, "dist": dist})
            else:
                min_intra_dist = dist if min_intra_dist is None else min(min_intra_dist, dist)
                if dist <= phash_threshold:
                    intra_near_dups.append({"id_a": id_a, "id_b": id_b, "dist": dist})

    if intra_near_dups:
        errors.append(f"Intra-split pHash near-duplicates found (<= {phash_threshold}): {intra_near_dups}")
    if cross_near_dups:
        errors.append(f"Cross-split pHash leakage near-duplicates found (<= {phash_threshold}): {cross_near_dups}")

    cross_group_overlap: list[str] = []
    if bool(config["deduplication"].get("check_cross_split_video_or_series_group", False)):
        dev_groups = {r.get("video_or_series_group", "") for r in sources_rows if r["split"] == "development" and r.get("video_or_series_group")}
        cand_groups = {r.get("video_or_series_group", "") for r in sources_rows if r["split"] == "candidate" and r.get("video_or_series_group")}
        cross_group_overlap = sorted(dev_groups & cand_groups)
        if cross_group_overlap:
            errors.append(f"Video/burst group overlap across splits: {cross_group_overlap}")

    # 5. Leakage & gitignore protection checks
    dev_id_set = {str(r["image_id"]) for r in dev_rows}
    cand_id_set = {str(r["image_id"]) for r in cand_rows}
    id_overlap = dev_id_set & cand_id_set
    if id_overlap:
        errors.append(f"Image ID overlap between development and candidate: {sorted(id_overlap)}")

    file_overlap = expected_dev_files & expected_cand_files
    if file_overlap:
        errors.append(f"File name overlap between development and candidate: {sorted(file_overlap)}")

    dev_shas = {r["sha256"] for r in dev_rows}
    cand_shas = {r["sha256"] for r in cand_rows}
    sha_overlap = dev_shas & cand_shas
    if sha_overlap:
        errors.append(f"SHA-256 overlap between development and candidate: {sorted(sha_overlap)}")

    public_csv_checks = {
        "manifest.csv": manifest_cols,
        "sources.csv": sources_cols,
        "licenses.csv": licenses_cols,
        "split_manifest.csv": split_cols,
        "duplicate_report.csv": dup_cols,
        "quarantine_manifest.csv": quar_cols,
    }
    leaked_columns: dict[str, list[str]] = {}
    for csv_name, cols in public_csv_checks.items():
        bad = [c for c in cols if c.lower() in PROHIBITED_PUBLIC_COLUMNS]
        if bad:
            leaked_columns[csv_name] = bad
    if leaked_columns:
        errors.append(f"Prohibited ground-truth columns found in public CSVs: {leaked_columns}")

    private_ok = True
    if bool(config["dataset"].get("require_private_coco_annotations", False)):
        private_dir = resolve_path(root, config["paths"]["private_eval_dir"])
        dev_priv_path = private_dir / "development_annotations.json"
        cand_priv_path = private_dir / "candidate_annotations.json"
        private_ok = dev_priv_path.is_file() and cand_priv_path.is_file()
        if not private_ok:
            errors.append("Private annotation files missing in evaluation/private/")

    gitignore_path = root / ".gitignore"
    gitignore_text = gitignore_path.read_text(encoding="utf-8") if gitignore_path.is_file() else ""
    required_ignores = [
        "data/development/images",
        "data/candidate/images",
        "evaluation/private",
        "backups/",
        "*.zip",
    ]
    missing_ignores = [pattern for pattern in required_ignores if pattern not in gitignore_text]
    if missing_ignores:
        errors.append(f".gitignore missing raw-data/backup protection rules: {missing_ignores}")

    # Check manifest SHA-256 checksum file
    checksum_file = resolve_path(root, config["paths"].get("manifest_checksum_file", "data/metadata/manifest.sha256"))
    checksum_verified = False
    if not checksum_file.is_file():
        errors.append(f"Manifest checksum file missing: {checksum_file}")
    else:
        checksum_mismatches = []
        for raw_line in checksum_file.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            parts = raw_line.split(None, 1)
            if len(parts) != 2:
                checksum_mismatches.append(f"Malformed checksum line: {raw_line}")
                continue
            expected_hash, rel_file = parts[0], parts[1].strip()
            target_file = root / rel_file
            if not target_file.is_file() or compute_sha256(target_file) != expected_hash:
                checksum_mismatches.append(rel_file)
        if checksum_mismatches:
            errors.append(f"Manifest checksum mismatches: {checksum_mismatches}")
        else:
            checksum_verified = True

    seed = int(config["dataset"]["seed"])
    split_seeds = {int(r["seed"]) for r in split_rows if r.get("seed")}
    reproducibility_status = "passed" if split_seeds == {seed} else "failed"
    if reproducibility_status != "passed":
        errors.append(f"Split manifest seed mismatch: expected {{{seed}}}, got {split_seeds}")

    report = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": len(errors) == 0,
        "dataset_type": config["dataset"].get("dataset_type", "unknown"),
        "seed": seed,
        "counts": {
            "target_total": target_total,
            "target_development_ratio": target_dev_ratio,
            "actual_total": actual_total,
            "actual_development": actual_dev,
            "actual_candidate": actual_cand,
            "actual_development_ratio": round(actual_dev_ratio, 4),
            "quarantined_count": len(quar_rows),
            "counts_match_target": counts_match_target,
        },
        "checks": {
            "license_compliance_passed": len(license_errors) == 0,
            "verified_attribution_required": require_verified_attr,
            "unverified_active_images_count": len(unverified_attr_ids),
            "corrupted_images_count": len(corrupted_images),
            "manifest_mismatches_count": len(manifest_mismatches),
            "exact_sha256_collisions_count": len(exact_collisions),
            "intra_split_near_duplicates_count": len(intra_near_dups),
            "cross_split_near_duplicates_count": len(cross_near_dups),
            "cross_split_video_or_series_overlap": len(cross_group_overlap),
            "min_intra_split_phash_distance": min_intra_dist,
            "min_cross_split_phash_distance": min_cross_dist,
            "phash_threshold": phash_threshold,
            "dev_cand_id_overlap_count": len(id_overlap),
            "dev_cand_sha256_overlap_count": len(sha_overlap),
            "quarantine_overlap_count": len(quar_overlap),
            "prohibited_public_columns_found": leaked_columns,
            "private_annotations_isolated": private_ok,
            "gitignore_protects_raw_data": len(missing_ignores) == 0,
            "manifest_checksums_verified": checksum_verified,
            f"reproducibility_seed_{seed}": reproducibility_status,
            "duplicate_report_rows": len(dup_rows),
        },
        "manifest_sha256": compute_sha256(manifest_path),
        "errors": errors,
        "warnings": warnings,
    }

    report_path = resolve_path(root, config["paths"]["validation_report_json"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Day16-DriveSearch dataset.")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to experiment YAML config.")
    args = parser.parse_args()

    report = run_validation(config_path=args.config)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
