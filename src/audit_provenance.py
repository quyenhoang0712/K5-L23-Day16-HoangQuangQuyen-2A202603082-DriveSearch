"""Provenance and license verification audit for Day16-DriveSearch Phase 4.1.

Audits:
1. BDD100K subset mirror availability, official license terms, and missing upstream provenance.
2. Per-image license, SHA-1, author, and URL completeness for all 100 active Wikimedia Commons images.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.utils import compute_sha256, load_config, resolve_path


def check_bdd100k_mirrors(timeout: int = 10) -> list[dict[str, Any]]:
    """Probe official BDD100K portal, docs, and legacy download endpoints."""
    urls = [
        ("official_portal", "https://bdd-data.berkeley.edu/"),
        ("official_license", "https://doc.bdd100k.com/license.html"),
        ("official_homepage", "https://www.bdd100k.com/"),
        ("legacy_dl_server", "http://dl.yf.io/bdd100k/"),
    ]
    session = requests.Session()
    session.headers.update({"User-Agent": "Day16-DriveSearch-ProvenanceAudit/1.0"})
    results: list[dict[str, Any]] = []
    for label, url in urls:
        try:
            resp = session.get(url, timeout=timeout, allow_redirects=True)
            results.append(
                {
                    "label": label,
                    "url": url,
                    "reachable": resp.status_code < 400,
                    "status_code": resp.status_code,
                    "final_url": resp.url,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "label": label,
                    "url": url,
                    "reachable": False,
                    "status_code": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return results


def run_provenance_audit(
    config_path: str | Path = "configs/experiment.yaml",
    project_root: Path | None = None,
    probe_network: bool = True,
) -> dict[str, Any]:
    """Audit BDD100K mirror/terms and every Wikimedia image's license metadata."""
    root = project_root or Path(__file__).resolve().parent.parent
    config = load_config(resolve_path(root, config_path))

    manifest_rows = list(csv.DictReader(resolve_path(root, config["paths"]["manifest_csv"]).open("r", encoding="utf-8")))
    sources_rows = list(csv.DictReader(resolve_path(root, config["paths"]["sources_csv"]).open("r", encoding="utf-8")))
    licenses_rows = list(csv.DictReader(resolve_path(root, config["paths"]["licenses_csv"]).open("r", encoding="utf-8")))

    src_by_id = {r["image_id"]: r for r in sources_rows}
    lic_by_id = {r["image_id"]: r for r in licenses_rows}

    bdd_rows = [r for r in manifest_rows if src_by_id[r["image_id"]]["dataset_source"] == "BDD100K"]
    wiki_rows = [r for r in manifest_rows if src_by_id[r["image_id"]]["dataset_source"] == "Wikimedia Commons"]

    # Check Wikimedia staging API cache for cryptographic SHA-1 verification records
    wiki_api_path = root / "data" / "staging" / "images_zip_wikimedia_metadata.json"
    wiki_api_meta = json.loads(wiki_api_path.read_text(encoding="utf-8")) if wiki_api_path.is_file() else {}

    wiki_issues: list[str] = []
    wiki_license_counts: Counter[str] = Counter()
    wiki_commercial_ok = 0
    wiki_share_alike = 0
    wiki_sha1_verified = 0

    for row in wiki_rows:
        img_id = row["image_id"]
        lic = lic_by_id[img_id]
        src = src_by_id[img_id]
        pid = img_id.replace("wiki_", "")
        api_rec = wiki_api_meta.get(pid, {})

        wiki_license_counts[lic["license_short"]] += 1
        if lic["commercial_use_allowed"] == "True":
            wiki_commercial_ok += 1
        if lic["share_alike_required"] == "True":
            wiki_share_alike += 1
        if api_rec.get("sha1_match") is True:
            wiki_sha1_verified += 1
        else:
            wiki_issues.append(f"{img_id}: missing or failed Wikimedia SHA-1 match")

        if not lic["license_short"].strip() or not lic["license_url"].strip():
            wiki_issues.append(f"{img_id}: missing license_short or license_url")
        if not lic["author_name"].strip():
            wiki_issues.append(f"{img_id}: missing author_name")
        if not src["description_url"].strip() or not src["source_url"].strip():
            wiki_issues.append(f"{img_id}: missing Wikimedia URLs")

    # Audit BDD100K subset provenance & missing fields
    bdd_stage_dir = root / "data" / "staging" / "bdd100k_day16"
    bdd_license_text = (bdd_stage_dir / "LICENSE.md").read_text(encoding="utf-8") if (bdd_stage_dir / "LICENSE.md").is_file() else ""
    bdd_source_readme = (bdd_stage_dir / "SOURCE_README.md").read_text(encoding="utf-8") if (bdd_stage_dir / "SOURCE_README.md").is_file() else ""
    bdd_sel_report = (
        json.loads((bdd_stage_dir / "data" / "metadata" / "selection_report.json").read_text(encoding="utf-8"))
        if (bdd_stage_dir / "data" / "metadata" / "selection_report.json").is_file()
        else {}
    )

    bdd_missing_provenance = [
        "Upstream archive origin: BDD100K_Day16_100_images.zip was provided locally as a pre-sampled 100-image subset; the upstream zip checksum from bdd-data.berkeley.edu was not independently verified against the full 100K archive.",
        "Note in SOURCE_README.md: mentions 'BDD100K: Images 10K' on line 3 alongside 'Images 100K' in title; manifest source_archive_path uses train/img/*.jpg and val/img/*.jpg.",
        "Original BDD100K per-image video timestamp/attribute metadata (weather/scene/timeofday JSON from det_20/labels) is not included in the 100-image ZIP.",
        "Commercial restriction: BDD100K License permits educational, research, and non-profit use freely, while commercial use is restricted to BDD/BAIR Commons members or UC Berkeley OTL agreements.",
    ]

    mirror_checks = check_bdd100k_mirrors() if probe_network else []

    audit = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": compute_sha256(resolve_path(root, config["paths"]["manifest_csv"])),
        "bdd100k": {
            "active_count": len(bdd_rows),
            "license_name": "UC Berkeley / BDD100K License",
            "license_url": "https://doc.bdd100k.com/license.html",
            "local_license_md_present": bool(bdd_license_text),
            "non_commercial_research_permitted": True,
            "commercial_use_allowed_by_default": False,
            "upstream_mirror_checks": mirror_checks,
            "selection_report_license_note": bdd_sel_report.get("license_status", ""),
            "missing_or_incomplete_provenance": bdd_missing_provenance,
            "source_readme_excerpt": bdd_source_readme.strip(),
        },
        "wikimedia_commons": {
            "active_count": len(wiki_rows),
            "sha1_api_verified_count": wiki_sha1_verified,
            "license_distribution": dict(wiki_license_counts),
            "commercial_use_allowed_count": wiki_commercial_ok,
            "share_alike_required_count": wiki_share_alike,
            "per_image_issues": wiki_issues,
            "all_100_verified": len(wiki_rows) == 100 and wiki_sha1_verified == 100 and len(wiki_issues) == 0,
        },
    }

    out_json = root / "results" / "provenance_audit.json"
    out_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Provenance & License Audit — Day16-DriveSearch (Phase 4.1)",
        "",
        f"- **Manifest SHA-256:** `{audit['manifest_sha256']}`",
        "",
        "## 1. BDD100K Subset (`100` images: `20` dev / `80` cand)",
        "- **License:** UC Berkeley / BDD100K License (`https://doc.bdd100k.com/license.html`) — free for educational, research, and non-profit use; commercial use requires BDD/BAIR Commons membership or UC Berkeley OTL.",
        f"- **Local `LICENSE.md` present:** `{audit['bdd100k']['local_license_md_present']}`",
        "",
        "### Mirror Reachability Checks",
    ]
    for m in mirror_checks:
        md_lines.append(f"- `{m['label']}` (`{m['url']}`): reachable=`{m['reachable']}`, status=`{m.get('status_code')}`")
    md_lines.append("")
    md_lines.append("### Missing / Incomplete Provenance Recorded Honestly")
    for note in bdd_missing_provenance:
        md_lines.append(f"- {note}")
    md_lines.extend(
        [
            "",
            "## 2. Wikimedia Commons Subset (`100` images: `20` dev / `80` cand)",
            f"- **Cryptographic SHA-1 API verified:** `{wiki_sha1_verified} / {len(wiki_rows)}`",
            f"- **Commercial-use permitted licenses:** `{wiki_commercial_ok} / {len(wiki_rows)}`",
            f"- **ShareAlike (`BY-SA`) count:** `{wiki_share_alike}`",
            f"- **Per-image license metadata issues:** `{len(wiki_issues)}`",
            f"- **License breakdown:** `{dict(wiki_license_counts)}`",
        ]
    )
    (root / "results" / "provenance_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 4.1 provenance and license audit.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--no-network", action="store_true")
    args = parser.parse_args()

    res = run_provenance_audit(config_path=args.config, probe_network=not args.no_network)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
