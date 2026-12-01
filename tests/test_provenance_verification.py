"""Unit and integration tests for Phase 3.3 provenance verification."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import struct
import tarfile
from pathlib import Path

import pytest

from src.verify_provenance import _inspect_dataset_ninja_sample, parse_zip_central_directory


def test_parse_zip_central_directory_standard_and_zip64() -> None:
    fname = b"bdd100k/images/100k/train/abc-123.jpg"
    # ZIP64 extra field with uncomp_size, comp_size, local_offset
    extra = struct.pack("<HHQQQ", 0x0001, 24, 12345, 6789, 5000000000)
    cd_record = (
        struct.pack(
            "<4sHHHHHHIIIHHHHHII",
            b"PK\x01\x02",
            45,
            45,
            0,
            8,
            0,
            0,
            0xDEADBEEF,
            0xFFFFFFFF,
            0xFFFFFFFF,
            len(fname),
            len(extra),
            0,
            0,
            0,
            0,
            0xFFFFFFFF,
        )
        + fname
        + extra
    )
    parsed = parse_zip_central_directory(cd_record)
    assert "abc-123.jpg" in parsed
    entry = parsed["abc-123.jpg"]
    assert entry["archive_path"] == fname.decode()
    assert entry["method"] == 8
    assert entry["crc32"] == 0xDEADBEEF
    assert entry["uncomp_size"] == 12345
    assert entry["comp_size"] == 6789
    assert entry["local_offset"] == 5000000000


def test_inspect_dataset_ninja_sample_tar(tmp_path: Path) -> None:
    tar_path = tmp_path / "sample.tar"
    img_bytes = b"\xff\xd8\xff\xe0TESTJPEGDATA"
    readme_bytes = b"# BDD100K Sample"

    with tarfile.open(tar_path, "w") as tf:
        ti_img = tarfile.TarInfo("train/img/sample_001.jpg")
        ti_img.size = len(img_bytes)
        tf.addfile(ti_img, io.BytesIO(img_bytes))

        ti_rd = tarfile.TarInfo("README.md")
        ti_rd.size = len(readme_bytes)
        tf.addfile(ti_rd, io.BytesIO(readme_bytes))

    res = _inspect_dataset_ninja_sample(tar_path)
    assert res["total_images"] == 1
    assert res["split_image_counts"] == {"train": 1}
    assert res["images_by_name"]["sample_001.jpg"]["sha256"] == hashlib.sha256(img_bytes).hexdigest()
    assert res["non_image_files"]["README.md"] == "# BDD100K Sample"


def test_real_provenance_outputs_if_present() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    report_path = repo_root / "results" / "provenance_verification.json"
    prov_csv = repo_root / "data" / "metadata" / "provenance.csv"
    if not (report_path.is_file() and prov_csv.is_file()):
        pytest.skip("Phase 3.3 provenance outputs not yet generated.")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    with prov_csv.open("r", newline="", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))

    assert len(rows) == 200
    assert report["manifest_sha256"] == "de49989235c591afdedd2f23e3dc9d3c36a62c909032be04ef8a518bb44adc5b"
    assert report["overall_status_counts"] == {"VERIFIED_OFFICIAL": 200}
    assert report["wikimedia_verification"]["sha1_and_license_verified_count"] == 100
    assert report["bdd100k_verification"]["dataset_ninja_10k_mirror"]["sha256_matches_out_of_100"] == 100
    assert report["bdd100k_verification"]["official_berkeley_source"]["sha256_matches_in_official_10k"] == 100
    assert all(
        r["provenance_status"] in {"VERIFIED_OFFICIAL", "VERIFIED_MIRROR", "PARTIALLY_VERIFIED", "UNVERIFIED"}
        for r in rows
    )
    # Never allow VERIFIED_OFFICIAL or VERIFIED_MIRROR without cryptographic hash match
    for r in rows:
        if r["provenance_status"] == "VERIFIED_OFFICIAL":
            assert r["verified_official"] == "True"
        elif r["provenance_status"] == "VERIFIED_MIRROR":
            assert r["verified_mirror"] == "True"
