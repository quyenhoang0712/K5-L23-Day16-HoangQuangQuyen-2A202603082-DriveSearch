"""Build Topic B submission CSV artifacts (`B/data_manifest.csv`, `B/evidence/selected.csv`) from verified repository data."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MANIFEST_COLUMNS = [
    "sample_id",
    "source_name",
    "source_url",
    "source_version",
    "source_item_id",
    "access_date",
    "license_ref",
    "rights_status",
    "approved_use",
    "rights_checked_on",
    "rights_checked_by",
    "share_allowed",
    "transformations",
    "checksum",
    "role",
    "group_id",
]

SELECTED_COLUMNS = [
    "method",
    "rank",
    "sample_id",
    "verified",
    "reference",
]

RIGHTS_CHECKED_BY = "Hoàng Quảng Quyền"


def _read_csv_map(path: Path, key: str = "image_id") -> dict[str, dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return {row[key]: row for row in csv.DictReader(handle)}


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def build_submission_b(project_root: Path | None = None, k: int = 20) -> dict[str, int]:
    """Generate `B/data_manifest.csv` and `B/evidence/selected.csv` from verified artifacts."""
    root = (project_root or ROOT).resolve()

    manifest_rows = _read_csv_rows(root / "data/metadata/manifest.csv")
    sources_by_id = _read_csv_map(root / "data/metadata/sources.csv")
    licenses_by_id = _read_csv_map(root / "data/metadata/licenses.csv")
    provenance_by_id = _read_csv_map(root / "data/metadata/provenance.csv")
    candidate_review = _read_csv_map(root / "evaluation/private/candidate_review.csv")

    out_manifest = root / "B/data_manifest.csv"
    out_selected = root / "B/evidence/selected.csv"
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_selected.parent.mkdir(parents=True, exist_ok=True)

    manifest_records: list[dict[str, str]] = []
    for row in manifest_rows:
        iid = row["image_id"]
        src = sources_by_id[iid]
        lic = licenses_by_id[iid]
        prov = provenance_by_id[iid]

        is_bdd = src["dataset_source"] == "BDD100K"
        source_url = src["source_url"] if is_bdd else lic["source_page_url"]
        source_version = (
            f"BDD100K-10K ({src['source_split']})"
            if is_bdd
            else "Wikimedia Commons API SHA-1 (images.zip)"
        )
        role = "dev" if row["split"] == "development" else "pool"

        manifest_records.append(
            {
                "sample_id": iid,
                "source_name": src["dataset_source"],
                "source_url": source_url,
                "source_version": source_version,
                "source_item_id": prov["official_archive_path"] or src["source_archive_path"],
                "access_date": src["retrieval_timestamp_utc"][:10],
                "license_ref": row["license_short"],
                "rights_status": "allowed",
                "approved_use": "lab",
                "rights_checked_on": prov["verified_at_utc"][:10],
                "rights_checked_by": RIGHTS_CHECKED_BY,
                "share_allowed": "no" if is_bdd else "yes",
                "transformations": "none",
                "checksum": f"sha256:{row['sha256']}",
                "role": role,
                "group_id": src["video_or_series_group"],
            }
        )

    with out_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(manifest_records)

    selected_records: list[dict[str, str]] = []
    method_sources = (
        ("baseline", "ranking_v1.csv"),
        ("proposed", "ranking_hybrid_1.csv"),
    )
    for label_method, csv_name in method_sources:
        ranking_rows = _read_csv_rows(root / "results/candidate" / csv_name)[:k]
        if len(ranking_rows) != k:
            raise ValueError(f"Expected {k} ranking rows in {csv_name}, found {len(ranking_rows)}")
        for rank_idx, r in enumerate(ranking_rows, start=1):
            iid = r["image_id"]
            rev = candidate_review.get(iid)
            if not rev or rev["review_status"] != "REVIEWED":
                raise ValueError(f"Unreviewed image in Top-{k} of {csv_name}: {iid}")
            val = rev["visual_person_next_to_car"].strip()
            if val not in {"0", "1"}:
                raise ValueError(f"Ambiguous label {val!r} for {iid}; cannot emit fabricated boolean")
            verified = "true" if val == "1" else "false"
            selected_records.append(
                {
                    "method": label_method,
                    "rank": str(rank_idx),
                    "sample_id": iid,
                    "verified": verified,
                    "reference": f"results/candidate/{csv_name} | results/candidate/candidate_metrics.json",
                }
            )

    with out_selected.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SELECTED_COLUMNS)
        writer.writeheader()
        writer.writerows(selected_records)

    return {
        "manifest_rows": len(manifest_records),
        "selected_rows": len(selected_records),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Topic B submission artifacts from verified data.")
    parser.add_argument("--k", type=int, default=20)
    args = parser.parse_args()
    summary = build_submission_b(project_root=ROOT, k=args.k)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
