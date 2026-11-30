"""Shared utilities for Day16-DriveSearch Phase 1 dataset preparation and validation."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imagehash
import requests
import yaml
from PIL import Image, ImageFile
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Ensure Pillow strictly rejects truncated images rather than silently loading partial pixels.
ImageFile.LOAD_TRUNCATED_IMAGES = False

COCO_LICENSE_TERMS: dict[int, dict[str, Any]] = {
    1: {
        "short": "CC BY-NC-SA 2.0",
        "usage_terms": "Attribution-NonCommercial-ShareAlike 2.0 Generic: credit author, non-commercial use only, share derivatives under same license.",
        "attribution_required": True,
        "commercial_use_allowed": False,
        "derivatives_allowed": True,
        "share_alike_required": True,
    },
    2: {
        "short": "CC BY-NC 2.0",
        "usage_terms": "Attribution-NonCommercial 2.0 Generic: credit author, non-commercial use only.",
        "attribution_required": True,
        "commercial_use_allowed": False,
        "derivatives_allowed": True,
        "share_alike_required": False,
    },
    3: {
        "short": "CC BY-NC-ND 2.0",
        "usage_terms": "Attribution-NonCommercial-NoDerivs 2.0 Generic: credit author, non-commercial use only, no derivatives.",
        "attribution_required": True,
        "commercial_use_allowed": False,
        "derivatives_allowed": False,
        "share_alike_required": False,
    },
    4: {
        "short": "CC BY 2.0",
        "usage_terms": "Attribution 2.0 Generic: free to share and adapt for any purpose (including commercial) with appropriate attribution.",
        "attribution_required": True,
        "commercial_use_allowed": True,
        "derivatives_allowed": True,
        "share_alike_required": False,
    },
    5: {
        "short": "CC BY-SA 2.0",
        "usage_terms": "Attribution-ShareAlike 2.0 Generic: free to share and adapt for any purpose with attribution and ShareAlike on adaptations.",
        "attribution_required": True,
        "commercial_use_allowed": True,
        "derivatives_allowed": True,
        "share_alike_required": True,
    },
    6: {
        "short": "CC BY-ND 2.0",
        "usage_terms": "Attribution-NoDerivs 2.0 Generic: share unadapted with attribution.",
        "attribution_required": True,
        "commercial_use_allowed": True,
        "derivatives_allowed": False,
        "share_alike_required": False,
    },
    7: {
        "short": "No known copyright restrictions",
        "usage_terms": "Flickr Commons / unknown specific license scope; excluded under strict Creative Commons verification policy.",
        "attribution_required": False,
        "commercial_use_allowed": False,
        "derivatives_allowed": False,
        "share_alike_required": False,
    },
    8: {
        "short": "US Government Work",
        "usage_terms": "United States Government Work (17 U.S.C. 105).",
        "attribution_required": False,
        "commercial_use_allowed": True,
        "derivatives_allowed": True,
        "share_alike_required": False,
    },
}

PROHIBITED_PUBLIC_COLUMNS = {
    "category",
    "categories",
    "category_id",
    "category_ids",
    "bbox",
    "bboxes",
    "segmentation",
    "caption",
    "captions",
    "annotations",
    "ground_truth",
    "label",
    "labels",
    "person_next_to_car",
    "rare_scenario",
    "target_scenario",
}

FLICKR_PHOTO_ID_RE = re.compile(r"staticflickr\.com/\d+/(\d+)_")


@dataclass(frozen=True)
class VerifiedImageInfo:
    """Verified image properties computed from disk."""

    width: int
    height: int
    file_size_bytes: int
    sha256: str
    phash: str


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML experiment configuration."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config file: {path}")
    return data


def resolve_path(project_root: Path, relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to project_root unless already absolute."""
    candidate = Path(relative_or_abs)
    return candidate if candidate.is_absolute() else project_root / candidate


def build_http_session(max_retries: int = 3, backoff_factor: float = 0.5) -> requests.Session:
    """Create a requests Session configured with retry and polite User-Agent."""
    session = requests.Session()
    retry = Retry(
        total=max_retries,
        connect=max_retries,
        read=max_retries,
        status=max_retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "Day16-DriveSearch-Phase1/1.0"})
    return session


def compute_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_and_hash_image(
    file_path: str | Path,
    hash_size: int = 8,
    expected_width: int | None = None,
    expected_height: int | None = None,
) -> VerifiedImageInfo:
    """Verify image integrity with Pillow and compute SHA-256 and pHash."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    file_size_bytes = path.stat().st_size
    if file_size_bytes <= 0:
        raise ValueError(f"Empty image file: {path}")

    with Image.open(path) as img:
        img.verify()

    with Image.open(path) as img:
        img.load()
        width, height = img.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions {width}x{height} for {path}")
        if expected_width is not None and width != expected_width:
            raise ValueError(f"Width mismatch for {path}: got {width}, expected {expected_width}")
        if expected_height is not None and height != expected_height:
            raise ValueError(f"Height mismatch for {path}: got {height}, expected {expected_height}")
        rgb_img = img.convert("RGB")
        phash_val = str(imagehash.phash(rgb_img, hash_size=hash_size))

    return VerifiedImageInfo(
        width=width,
        height=height,
        file_size_bytes=file_size_bytes,
        sha256=compute_sha256(path),
        phash=phash_val,
    )


def phash_hamming_distance(phash_a: str, phash_b: str) -> int:
    """Compute Hamming distance between two hex pHash strings."""
    return int(imagehash.hex_to_hash(phash_a) - imagehash.hex_to_hash(phash_b))


def extract_flickr_photo_id(flickr_url: str | None) -> str:
    """Extract numeric Flickr photo ID from a COCO flickr_url string."""
    if not flickr_url:
        return ""
    match = FLICKR_PHOTO_ID_RE.search(flickr_url)
    return match.group(1) if match else ""


def get_license_policy_metadata(
    license_id: int | None,
    coco_licenses: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Return normalized license details and usage terms for a COCO license ID."""
    if license_id is None or license_id not in coco_licenses:
        return {
            "license_id": -1 if license_id is None else license_id,
            "license_name": "Unknown",
            "license_short": "Unknown",
            "license_url": "",
            "usage_terms": "Unknown or missing license; must be excluded.",
            "attribution_required": True,
            "commercial_use_allowed": False,
            "derivatives_allowed": False,
            "share_alike_required": False,
            "is_known": False,
        }

    coco_entry = coco_licenses[license_id]
    terms = COCO_LICENSE_TERMS.get(
        license_id,
        {
            "short": coco_entry.get("name", f"License {license_id}"),
            "usage_terms": f"Refer to {coco_entry.get('url', '')}",
            "attribution_required": True,
            "commercial_use_allowed": False,
            "derivatives_allowed": False,
            "share_alike_required": False,
        },
    )
    return {
        "license_id": int(license_id),
        "license_name": str(coco_entry.get("name", "")),
        "license_short": str(terms["short"]),
        "license_url": str(coco_entry.get("url", "")),
        "usage_terms": str(terms["usage_terms"]),
        "attribution_required": bool(terms["attribution_required"]),
        "commercial_use_allowed": bool(terms["commercial_use_allowed"]),
        "derivatives_allowed": bool(terms["derivatives_allowed"]),
        "share_alike_required": bool(terms["share_alike_required"]),
        "is_known": True,
    }
