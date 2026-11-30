"""Phase 1 / 1.1 dataset preparation script for Day16-DriveSearch.

Selects, downloads, verifies, deduplicates, attributes, holds unverified
images, replaces from the remaining valid COCO pool, splits (~20/80), and
computes immutable manifest checksums without leaking private ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import threading
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image
from tqdm import tqdm

from src.utils import (
    build_http_session,
    compute_sha256,
    extract_flickr_photo_id,
    get_license_policy_metadata,
    load_config,
    phash_hamming_distance,
    resolve_path,
    verify_and_hash_image,
)

_THREAD_LOCAL = threading.local()


def _get_thread_session(max_retries: int, backoff_factor: float):
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = build_http_session(max_retries=max_retries, backoff_factor=backoff_factor)
        _THREAD_LOCAL.session = session
    return session


def download_file_resumable(
    url: str,
    dest_path: Path,
    timeout: int = 20,
    max_retries: int = 3,
    backoff_factor: float = 0.5,
    show_progress: bool = False,
    desc: str = "",
) -> bool:
    """Download a URL to dest_path using .part temporary file and HTTP Range resume."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")
    session = _get_thread_session(max_retries=max_retries, backoff_factor=backoff_factor)

    existing_bytes = part_path.stat().st_size if part_path.exists() else 0
    headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else {}

    response = session.get(url, headers=headers, stream=True, timeout=timeout)
    if response.status_code == 416 and existing_bytes > 0:
        part_path.replace(dest_path)
        return True

    if response.status_code == 200 and existing_bytes > 0:
        existing_bytes = 0
        mode = "wb"
    elif response.status_code == 206:
        mode = "ab"
    elif response.status_code == 200:
        mode = "wb"
    else:
        response.close()
        return False

    total_header = response.headers.get("Content-Length")
    total_bytes = int(total_header) + existing_bytes if total_header and total_header.isdigit() else None

    pbar = None
    if show_progress:
        pbar = tqdm(
            total=total_bytes,
            initial=existing_bytes,
            unit="B",
            unit_scale=True,
            desc=desc or dest_path.name,
        )

    try:
        with part_path.open(mode) as out_handle:
            for chunk in response.iter_content(chunk_size=65536):
                if chunk:
                    out_handle.write(chunk)
                    if pbar is not None:
                        pbar.update(len(chunk))
    finally:
        response.close()
        if pbar is not None:
            pbar.close()

    part_path.replace(dest_path)
    return True


def ensure_coco_annotations(config: dict[str, Any], project_root: Path) -> tuple[Path, Path]:
    """Ensure instances_val2017.json and captions_val2017.json exist in cache."""
    cache_dir = resolve_path(project_root, config["paths"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    instances_member = config["dataset"]["instances_member"]
    captions_member = config["dataset"]["captions_member"]
    instances_path = cache_dir / instances_member
    captions_path = cache_dir / captions_member

    if instances_path.is_file() and captions_path.is_file():
        return instances_path, captions_path

    zip_path = cache_dir / "annotations_trainval2017.zip"
    if not zip_path.is_file():
        ok = download_file_resumable(
            url=config["dataset"]["annotations_url"],
            dest_path=zip_path,
            timeout=60,
            max_retries=config["download"]["max_retries"],
            backoff_factor=config["download"]["backoff_factor"],
            show_progress=True,
            desc="annotations_trainval2017.zip",
        )
        if not ok:
            raise RuntimeError(f"Failed to download COCO annotations from {config['dataset']['annotations_url']}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        if not instances_path.is_file():
            zf.extract(instances_member, cache_dir)
        if not captions_path.is_file():
            zf.extract(captions_member, cache_dir)

    return instances_path, captions_path


def select_eligible_pool(
    instances_data: dict[str, Any],
    traffic_categories: list[str],
    preferred_license_ids: list[int],
    excluded_license_ids: list[int],
    strict_preferred_only: bool,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter COCO val2017 images by traffic vehicle presence and license policy, then sort & shuffle deterministically.

    IMPORTANT: Never inspects 'person', spatial relations, or captions.
    """
    target_cat_names = set(traffic_categories)
    cat_id_to_name = {int(c["id"]): c["name"] for c in instances_data["categories"]}
    target_cat_ids = {cid for cid, name in cat_id_to_name.items() if name in target_cat_names}

    traffic_image_ids: set[int] = set()
    for ann in instances_data["annotations"]:
        if int(ann["category_id"]) in target_cat_ids:
            traffic_image_ids.add(int(ann["image_id"]))

    coco_licenses = {int(lic["id"]): lic for lic in instances_data.get("licenses", [])}
    preferred_set = set(int(x) for x in preferred_license_ids)
    excluded_set = set(int(x) for x in excluded_license_ids)

    traffic_license_counts: Counter[str] = Counter()
    rejected_license_counts: Counter[str] = Counter()
    eligible_tier1: list[dict[str, Any]] = []
    eligible_tier2: list[dict[str, Any]] = []

    sorted_images = sorted(instances_data["images"], key=lambda item: int(item["id"]))
    for img in sorted_images:
        img_id = int(img["id"])
        if img_id not in traffic_image_ids:
            continue

        lic_id_raw = img.get("license")
        lic_id = int(lic_id_raw) if lic_id_raw is not None else None
        lic_meta = get_license_policy_metadata(lic_id, coco_licenses)
        traffic_license_counts[lic_meta["license_short"]] += 1

        if not lic_meta["is_known"] or lic_meta["license_id"] in excluded_set:
            rejected_license_counts[lic_meta["license_short"]] += 1
            continue

        if lic_meta["license_id"] in preferred_set:
            eligible_tier1.append(img)
        elif not strict_preferred_only:
            eligible_tier2.append(img)
        else:
            rejected_license_counts[lic_meta["license_short"]] += 1

    rng = random.Random(seed)
    rng.shuffle(eligible_tier1)
    rng.shuffle(eligible_tier2)
    ordered_pool = eligible_tier1 + eligible_tier2

    pool_stats = {
        "total_coco_val2017_images": len(instances_data["images"]),
        "traffic_scope_categories": sorted(target_cat_names),
        "total_traffic_images": len(traffic_image_ids),
        "traffic_license_distribution": dict(traffic_license_counts),
        "license_excluded_count": sum(rejected_license_counts.values()),
        "license_excluded_breakdown": dict(rejected_license_counts),
        "eligible_preferred_count": len(eligible_tier1),
        "eligible_fallback_count": len(eligible_tier2),
        "total_eligible_pool": len(ordered_pool),
    }
    return ordered_pool, pool_stats


def _extract_exif_author(image_path: Path) -> str:
    try:
        with Image.open(image_path) as im:
            exif = {ExifTags.TAGS.get(k, k): v for k, v in im.getexif().items()}
            for key in ("Artist", "Copyright"):
                val = exif.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    except Exception:
        pass
    return ""


def _download_single_image(
    img_record: dict[str, Any],
    cache_images_dir: Path,
    timeout: int,
    max_retries: int,
    backoff_factor: float,
    use_cache: bool,
    verify_dimensions_match_coco: bool,
    hash_size: int,
) -> dict[str, Any]:
    file_name = img_record["file_name"]
    cached_path = cache_images_dir / file_name

    if use_cache and cached_path.is_file():
        try:
            info = verify_and_hash_image(
                cached_path,
                hash_size=hash_size,
                expected_width=int(img_record["width"]) if verify_dimensions_match_coco else None,
                expected_height=int(img_record["height"]) if verify_dimensions_match_coco else None,
            )
            return {"status": "ok", "from_cache": True, "path": cached_path, "info": info}
        except Exception:
            cached_path.unlink(missing_ok=True)

    urls = [u for u in (img_record.get("coco_url"), img_record.get("flickr_url")) if u]
    downloaded = False
    last_error = "no_url"
    for url in urls:
        try:
            ok = download_file_resumable(
                url=url,
                dest_path=cached_path,
                timeout=timeout,
                max_retries=max_retries,
                backoff_factor=backoff_factor,
                show_progress=False,
            )
            if ok:
                downloaded = True
                break
            last_error = f"http_error:{url}"
        except Exception as exc:
            last_error = str(exc)

    if not downloaded:
        return {"status": "download_failed", "error": last_error}

    try:
        info = verify_and_hash_image(
            cached_path,
            hash_size=hash_size,
            expected_width=int(img_record["width"]) if verify_dimensions_match_coco else None,
            expected_height=int(img_record["height"]) if verify_dimensions_match_coco else None,
        )
        return {"status": "ok", "from_cache": False, "path": cached_path, "info": info}
    except Exception as exc:
        return {"status": "corrupted_image", "error": str(exc)}


def _lookup_flickr_oembed(
    flickr_url: str,
    oembed_base_url: str,
    timeout: int,
    max_retries: int,
    backoff_factor: float,
) -> dict[str, str]:
    photo_id = extract_flickr_photo_id(flickr_url)
    if not photo_id:
        return {
            "flickr_photo_id": "",
            "author_name": "Unknown",
            "author_url": "",
            "flickr_web_page": "",
            "attribution_status": "missing_photo_id",
        }

    session = _get_thread_session(max_retries=max_retries, backoff_factor=backoff_factor)
    query_target = f"http://www.flickr.com/photos/any/{photo_id}/"
    try:
        resp = session.get(
            oembed_base_url,
            params={"format": "json", "url": query_target},
            timeout=timeout,
        )
        if resp.status_code == 200:
            payload = resp.json()
            author_name = str(payload.get("author_name") or "").strip()
            if author_name:
                return {
                    "flickr_photo_id": photo_id,
                    "author_name": author_name,
                    "author_url": str(payload.get("author_url") or ""),
                    "flickr_web_page": str(payload.get("web_page") or ""),
                    "attribution_status": "verified_flickr_oembed",
                }
        return {
            "flickr_photo_id": photo_id,
            "author_name": f"Unavailable (Flickr oEmbed HTTP {resp.status_code})",
            "author_url": "",
            "flickr_web_page": "",
            "attribution_status": f"oembed_http_{resp.status_code}",
        }
    except Exception as exc:
        return {
            "flickr_photo_id": photo_id,
            "author_name": "Unavailable (lookup error)",
            "author_url": "",
            "flickr_web_page": "",
            "attribution_status": f"oembed_error:{type(exc).__name__}",
        }


def fetch_flickr_attributions(
    records: list[dict[str, Any]],
    cache_path: Path,
    oembed_base_url: str,
    max_workers: int,
    timeout: int,
    max_retries: int,
    backoff_factor: float,
    enabled: bool = True,
) -> dict[int, dict[str, str]]:
    """Fetch and cache Flickr author attribution without storing descriptive titles."""
    cache: dict[str, dict[str, str]] = {}
    if cache_path.is_file():
        with cache_path.open("r", encoding="utf-8") as handle:
            cache = json.load(handle)

    results: dict[int, dict[str, str]] = {}
    to_fetch: list[dict[str, Any]] = []

    for rec in records:
        img_id = int(rec["id"])
        photo_id = extract_flickr_photo_id(rec.get("flickr_url", ""))
        if not enabled:
            results[img_id] = {
                "flickr_photo_id": photo_id,
                "author_name": "Not queried (offline mode)",
                "author_url": "",
                "flickr_web_page": "",
                "attribution_status": "skipped",
            }
        elif photo_id and photo_id in cache:
            results[img_id] = cache[photo_id]
        else:
            to_fetch.append(rec)

    if to_fetch and enabled:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _lookup_flickr_oembed,
                    rec.get("flickr_url", ""),
                    oembed_base_url,
                    timeout,
                    max_retries,
                    backoff_factor,
                ): rec
                for rec in to_fetch
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Flickr attribution"):
                rec = futures[future]
                img_id = int(rec["id"])
                attr = future.result()
                results[img_id] = attr
                if attr["flickr_photo_id"]:
                    cache[attr["flickr_photo_id"]] = attr

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=2, ensure_ascii=False)

    return results


def _clear_image_directory(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for item in directory.iterdir():
        if item.is_file() and item.name != ".gitkeep":
            item.unlink()


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _compute_split_counts(
    actual_total: int,
    target_total: int,
    dev_target: int,
    split_ratio_dev: float,
) -> tuple[int, int]:
    if actual_total == target_total:
        return dev_target, target_total - dev_target
    dev_count = max(1, round(actual_total * split_ratio_dev)) if actual_total > 1 else actual_total
    dev_count = min(dev_count, actual_total)
    return dev_count, actual_total - dev_count


def run_download_pipeline(
    config_path: str | Path,
    project_root: Path | None = None,
    skip_flickr_lookup: bool = False,
) -> dict[str, Any]:
    """Execute Phase 1 / 1.1 dataset selection, attribution verification, HOLD, deduplication, splitting, and checksums."""
    root = project_root or Path(__file__).resolve().parent.parent
    config = load_config(resolve_path(root, config_path))

    instances_path, captions_path = ensure_coco_annotations(config, root)
    with instances_path.open("r", encoding="utf-8") as handle:
        instances_data = json.load(handle)
    with captions_path.open("r", encoding="utf-8") as handle:
        captions_data = json.load(handle)

    seed = int(config["dataset"]["seed"])
    target_total = int(config["dataset"]["target_total_images"])
    dev_target = int(config["dataset"]["splits"]["development"])
    cand_target = int(config["dataset"]["splits"]["candidate"])
    split_ratio_dev = float(config["dataset"].get("split_ratio_development", dev_target / target_total))
    if dev_target + cand_target != target_total:
        raise ValueError("Sum of development and candidate targets must equal target_total_images")

    ordered_pool, pool_stats = select_eligible_pool(
        instances_data=instances_data,
        traffic_categories=config["dataset"]["traffic_categories"],
        preferred_license_ids=config["licensing"]["preferred_license_ids"],
        excluded_license_ids=config["licensing"]["excluded_license_ids"],
        strict_preferred_only=bool(config["licensing"]["strict_preferred_only"]),
        seed=seed,
    )

    cache_dir = resolve_path(root, config["paths"]["cache_dir"])
    cache_images_dir = cache_dir / "images"
    cache_images_dir.mkdir(parents=True, exist_ok=True)
    hold_dir = resolve_path(root, config["paths"].get("hold_images_dir", "data/hold/images"))
    _clear_image_directory(hold_dir)

    dl_cfg = config["download"]
    dedup_cfg = config["deduplication"]
    lic_cfg = config["licensing"]
    hash_size = int(dedup_cfg["phash_hash_size"])
    phash_threshold = int(dedup_cfg["phash_max_hamming_distance"])
    audit_threshold = int(dedup_cfg["audit_near_pair_threshold"])
    batch_buffer = int(dl_cfg["batch_buffer_size"])
    flickr_enabled = bool(lic_cfg["fetch_flickr_attribution"]) and not skip_flickr_lookup
    require_verified_attr = bool(lic_cfg.get("require_verified_attribution", False)) and flickr_enabled

    accepted: list[dict[str, Any]] = []
    hold_rows: list[dict[str, Any]] = []
    seen_sha256: dict[str, int] = {}
    duplicate_rows: list[dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()
    cache_hits = 0
    fresh_downloads = 0
    flickr_cache_path = cache_dir / "flickr_oembed_cache.json"
    coco_licenses = {int(lic["id"]): lic for lic in instances_data.get("licenses", [])}

    cursor = 0
    while len(accepted) < target_total and cursor < len(ordered_pool):
        remaining_needed = target_total - len(accepted)
        batch_size = min(len(ordered_pool) - cursor, remaining_needed + batch_buffer)
        batch = ordered_pool[cursor : cursor + batch_size]
        cursor += batch_size

        batch_results: dict[int, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=int(dl_cfg["max_workers"])) as executor:
            futures = {
                executor.submit(
                    _download_single_image,
                    rec,
                    cache_images_dir,
                    int(dl_cfg["request_timeout_seconds"]),
                    int(dl_cfg["max_retries"]),
                    float(dl_cfg["backoff_factor"]),
                    bool(dl_cfg["use_cache"]),
                    bool(dl_cfg["verify_dimensions_match_coco"]),
                    hash_size,
                ): int(rec["id"])
                for rec in batch
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading & verifying batch"):
                img_id = futures[future]
                batch_results[img_id] = future.result()

        # Fetch Flickr attribution for valid images in this batch if attribution gating is enabled.
        valid_batch_records = [rec for rec in batch if batch_results[int(rec["id"])]["status"] == "ok"]
        batch_attributions: dict[int, dict[str, str]] = {}
        if valid_batch_records and flickr_enabled:
            batch_attributions = fetch_flickr_attributions(
                records=valid_batch_records,
                cache_path=flickr_cache_path,
                oembed_base_url=lic_cfg["flickr_oembed_url"],
                max_workers=int(dl_cfg["max_workers"]),
                timeout=int(dl_cfg["request_timeout_seconds"]),
                max_retries=int(dl_cfg["max_retries"]),
                backoff_factor=float(dl_cfg["backoff_factor"]),
                enabled=True,
            )

        # Process sequentially in exact deterministic seed order.
        for rec in batch:
            if len(accepted) >= target_total:
                break
            img_id = int(rec["id"])
            res = batch_results[img_id]
            if res["status"] != "ok":
                rejection_counts[res["status"]] += 1
                continue

            if res["from_cache"]:
                cache_hits += 1
            else:
                fresh_downloads += 1

            info = res["info"]
            attr = batch_attributions.get(
                img_id,
                {
                    "flickr_photo_id": extract_flickr_photo_id(rec.get("flickr_url", "")),
                    "author_name": "Not queried (offline mode)" if not flickr_enabled else "Unknown",
                    "author_url": "",
                    "flickr_web_page": "",
                    "attribution_status": "skipped" if not flickr_enabled else "unknown",
                },
            )

            # Check attribution verification gate (Phase 1.1) before accepting into active splits.
            if require_verified_attr and attr.get("attribution_status") != "verified_flickr_oembed":
                exif_author = _extract_exif_author(res["path"])
                if exif_author:
                    attr = {
                        **attr,
                        "author_name": exif_author,
                        "attribution_status": "verified_exif",
                    }
                else:
                    rejection_counts["attribution_unverified_hold"] += 1
                    hold_dest = hold_dir / rec["file_name"]
                    shutil.copy2(res["path"], hold_dest)
                    lic_meta = get_license_policy_metadata(int(rec["license"]), coco_licenses)
                    hold_rows.append(
                        {
                            "image_id": img_id,
                            "file_name": rec["file_name"],
                            "hold_path": str(hold_dest.relative_to(root)),
                            "license_id": lic_meta["license_id"],
                            "license_short": lic_meta["license_short"],
                            "flickr_url": rec.get("flickr_url", ""),
                            "flickr_photo_id": attr.get("flickr_photo_id", ""),
                            "attribution_status": attr.get("attribution_status", "unknown"),
                            "reason": "attribution_unverified_moved_to_hold",
                            "sha256": info.sha256,
                        }
                    )
                    continue

            if dedup_cfg["check_sha256"] and info.sha256 in seen_sha256:
                other_id = seen_sha256[info.sha256]
                rejection_counts["exact_duplicate"] += 1
                duplicate_rows.append(
                    {
                        "check_type": "exact_sha256",
                        "image_id_1": other_id,
                        "split_1": "accepted_pool",
                        "image_id_2": img_id,
                        "split_2": "rejected",
                        "sha256_match": True,
                        "phash_1": "",
                        "phash_2": info.phash,
                        "hamming_distance": 0,
                        "threshold": phash_threshold,
                        "status": "duplicate_detected",
                        "action": "rejected_candidate",
                    }
                )
                continue

            near_match = None
            if dedup_cfg["check_phash"]:
                for existing in accepted:
                    dist = phash_hamming_distance(existing["info"].phash, info.phash)
                    if dist <= phash_threshold:
                        near_match = (existing, dist)
                        break

            if near_match is not None:
                existing, dist = near_match
                rejection_counts["near_duplicate"] += 1
                duplicate_rows.append(
                    {
                        "check_type": "near_phash",
                        "image_id_1": int(existing["record"]["id"]),
                        "split_1": "accepted_pool",
                        "image_id_2": img_id,
                        "split_2": "rejected",
                        "sha256_match": False,
                        "phash_1": existing["info"].phash,
                        "phash_2": info.phash,
                        "hamming_distance": dist,
                        "threshold": phash_threshold,
                        "status": "near_duplicate_detected",
                        "action": "rejected_candidate",
                    }
                )
                continue

            seen_sha256[info.sha256] = img_id
            accepted.append(
                {
                    "record": rec,
                    "info": info,
                    "cache_path": res["path"],
                    "attribution": attr,
                    "selection_rank": len(accepted) + 1,
                }
            )

    # Split accepted pool deterministically (~20/80 when < target_total, exact 40/160 when == 200).
    actual_total = len(accepted)
    actual_dev_count, actual_cand_count = _compute_split_counts(
        actual_total=actual_total,
        target_total=target_total,
        dev_target=dev_target,
        split_ratio_dev=split_ratio_dev,
    )

    dev_dir = resolve_path(root, config["paths"]["development_images_dir"])
    cand_dir = resolve_path(root, config["paths"]["candidate_images_dir"])
    _clear_image_directory(dev_dir)
    _clear_image_directory(cand_dir)

    for idx, item in enumerate(accepted):
        split_name = "development" if idx < actual_dev_count else "candidate"
        item["split"] = split_name
        target_dir = dev_dir if split_name == "development" else cand_dir
        dest_file = target_dir / item["record"]["file_name"]
        shutil.copy2(item["cache_path"], dest_file)
        item["relative_path"] = str(dest_file.relative_to(root))

    retrieval_timestamp = datetime.now(timezone.utc).isoformat()

    manifest_rows: list[dict[str, Any]] = []
    sources_rows: list[dict[str, Any]] = []
    licenses_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    selected_license_counts: Counter[str] = Counter()

    for item in accepted:
        rec = item["record"]
        info = item["info"]
        img_id = int(rec["id"])
        split_name = item["split"]
        lic_meta = get_license_policy_metadata(int(rec["license"]), coco_licenses)
        attr = item["attribution"]
        selected_license_counts[lic_meta["license_short"]] += 1

        manifest_rows.append(
            {
                "image_id": img_id,
                "file_name": rec["file_name"],
                "relative_path": item["relative_path"],
                "split": split_name,
                "source": f"COCO {config['dataset']['source_version']} {config['dataset']['coco_split']}",
                "source_url": rec.get("coco_url", ""),
                "width": info.width,
                "height": info.height,
                "file_size_bytes": info.file_size_bytes,
                "sha256": info.sha256,
                "phash": info.phash,
                "license_id": lic_meta["license_id"],
                "license_short": lic_meta["license_short"],
                "license_url": lic_meta["license_url"],
                "author_name": attr.get("author_name", "Unknown"),
            }
        )

        sources_rows.append(
            {
                "image_id": img_id,
                "file_name": rec["file_name"],
                "split": split_name,
                "dataset_source": config["dataset"]["source_name"],
                "dataset_version": config["dataset"]["source_version"],
                "coco_split": config["dataset"]["coco_split"],
                "coco_url": rec.get("coco_url", ""),
                "flickr_url": rec.get("flickr_url", ""),
                "flickr_photo_id": attr.get("flickr_photo_id", ""),
                "flickr_web_page": attr.get("flickr_web_page", ""),
                "date_captured": rec.get("date_captured", ""),
                "retrieval_timestamp_utc": retrieval_timestamp,
            }
        )

        licenses_rows.append(
            {
                "image_id": img_id,
                "file_name": rec["file_name"],
                "split": split_name,
                "license_id": lic_meta["license_id"],
                "license_name": lic_meta["license_name"],
                "license_short": lic_meta["license_short"],
                "license_url": lic_meta["license_url"],
                "usage_terms": lic_meta["usage_terms"],
                "attribution_required": lic_meta["attribution_required"],
                "commercial_use_allowed": lic_meta["commercial_use_allowed"],
                "derivatives_allowed": lic_meta["derivatives_allowed"],
                "share_alike_required": lic_meta["share_alike_required"],
                "author_name": attr.get("author_name", "Unknown"),
                "author_url": attr.get("author_url", ""),
                "source_page_url": attr.get("flickr_web_page", "") or rec.get("flickr_url", ""),
                "attribution_status": attr.get("attribution_status", "unknown"),
            }
        )

        split_rows.append(
            {
                "image_id": img_id,
                "file_name": rec["file_name"],
                "split": split_name,
                "relative_path": item["relative_path"],
                "sha256": info.sha256,
                "phash": info.phash,
                "seed": seed,
                "selection_rank": item["selection_rank"],
            }
        )

    # Audit closest retained pairs across final images.
    min_cross_split_pair: tuple[int, dict[str, Any], dict[str, Any]] | None = None
    for i in range(len(accepted)):
        for j in range(i + 1, len(accepted)):
            a, b = accepted[i], accepted[j]
            dist = phash_hamming_distance(a["info"].phash, b["info"].phash)
            is_cross = a["split"] != b["split"]
            if is_cross and (min_cross_split_pair is None or dist < min_cross_split_pair[0]):
                min_cross_split_pair = (dist, a, b)
            if dist <= audit_threshold:
                duplicate_rows.append(
                    {
                        "check_type": "retained_near_pair_audit",
                        "image_id_1": int(a["record"]["id"]),
                        "split_1": a["split"],
                        "image_id_2": int(b["record"]["id"]),
                        "split_2": b["split"],
                        "sha256_match": False,
                        "phash_1": a["info"].phash,
                        "phash_2": b["info"].phash,
                        "hamming_distance": dist,
                        "threshold": phash_threshold,
                        "status": "distinct_above_threshold",
                        "action": "retained",
                    }
                )

    if min_cross_split_pair is not None:
        dist, a, b = min_cross_split_pair
        if dist > audit_threshold:
            duplicate_rows.append(
                {
                    "check_type": "min_cross_split_distance",
                    "image_id_1": int(a["record"]["id"]),
                    "split_1": a["split"],
                    "image_id_2": int(b["record"]["id"]),
                    "split_2": b["split"],
                    "sha256_match": False,
                    "phash_1": a["info"].phash,
                    "phash_2": b["info"].phash,
                    "hamming_distance": dist,
                    "threshold": phash_threshold,
                    "status": "clean_no_leakage",
                    "action": "retained",
                }
            )

    manifest_path = resolve_path(root, config["paths"]["manifest_csv"])
    sources_path = resolve_path(root, config["paths"]["sources_csv"])
    licenses_path = resolve_path(root, config["paths"]["licenses_csv"])
    split_manifest_path = resolve_path(root, config["paths"]["split_manifest_csv"])
    duplicate_report_path = resolve_path(root, config["paths"]["duplicate_report_csv"])
    hold_manifest_path = resolve_path(root, config["paths"].get("hold_manifest_csv", "data/metadata/hold_manifest.csv"))

    _write_csv(
        manifest_path,
        [
            "image_id",
            "file_name",
            "relative_path",
            "split",
            "source",
            "source_url",
            "width",
            "height",
            "file_size_bytes",
            "sha256",
            "phash",
            "license_id",
            "license_short",
            "license_url",
            "author_name",
        ],
        manifest_rows,
    )
    _write_csv(
        sources_path,
        [
            "image_id",
            "file_name",
            "split",
            "dataset_source",
            "dataset_version",
            "coco_split",
            "coco_url",
            "flickr_url",
            "flickr_photo_id",
            "flickr_web_page",
            "date_captured",
            "retrieval_timestamp_utc",
        ],
        sources_rows,
    )
    _write_csv(
        licenses_path,
        [
            "image_id",
            "file_name",
            "split",
            "license_id",
            "license_name",
            "license_short",
            "license_url",
            "usage_terms",
            "attribution_required",
            "commercial_use_allowed",
            "derivatives_allowed",
            "share_alike_required",
            "author_name",
            "author_url",
            "source_page_url",
            "attribution_status",
        ],
        licenses_rows,
    )
    _write_csv(
        split_manifest_path,
        [
            "image_id",
            "file_name",
            "split",
            "relative_path",
            "sha256",
            "phash",
            "seed",
            "selection_rank",
        ],
        split_rows,
    )
    _write_csv(
        duplicate_report_path,
        [
            "check_type",
            "image_id_1",
            "split_1",
            "image_id_2",
            "split_2",
            "sha256_match",
            "phash_1",
            "phash_2",
            "hamming_distance",
            "threshold",
            "status",
            "action",
        ],
        duplicate_rows,
    )
    _write_csv(
        hold_manifest_path,
        [
            "image_id",
            "file_name",
            "hold_path",
            "license_id",
            "license_short",
            "flickr_url",
            "flickr_photo_id",
            "attribution_status",
            "reason",
            "sha256",
        ],
        hold_rows,
    )

    # Save immutable SHA-256 checksums for metadata manifests.
    checksum_targets = [
        manifest_path,
        sources_path,
        licenses_path,
        split_manifest_path,
        duplicate_report_path,
        hold_manifest_path,
    ]
    checksum_lines = []
    manifest_checksums: dict[str, str] = {}
    for target in checksum_targets:
        rel = str(target.relative_to(root))
        digest = compute_sha256(target)
        manifest_checksums[rel] = digest
        checksum_lines.append(f"{digest}  {rel}\n")

    checksum_file = resolve_path(root, config["paths"].get("manifest_checksum_file", "data/metadata/manifest.sha256"))
    checksum_file.write_text("".join(checksum_lines), encoding="utf-8")

    # Save private original annotations ONLY inside evaluation/private/.
    private_dir = resolve_path(root, config["paths"]["private_eval_dir"])
    private_dir.mkdir(parents=True, exist_ok=True)
    dev_ids = {int(item["record"]["id"]) for item in accepted if item["split"] == "development"}
    cand_ids = {int(item["record"]["id"]) for item in accepted if item["split"] == "candidate"}

    for split_name, id_set in (("development", dev_ids), ("candidate", cand_ids)):
        split_payload = {
            "notice": "PRIVATE EVALUATION GROUND TRUTH - DO NOT EXPOSE TO RETRIEVAL ALGORITHM",
            "split": split_name,
            "info": instances_data.get("info", {}),
            "licenses": instances_data.get("licenses", []),
            "categories": instances_data.get("categories", []),
            "images": [img for img in instances_data["images"] if int(img["id"]) in id_set],
            "annotations": [ann for ann in instances_data["annotations"] if int(ann["image_id"]) in id_set],
            "captions": [cap for cap in captions_data["annotations"] if int(cap["image_id"]) in id_set],
        }
        with (private_dir / f"{split_name}_annotations.json").open("w", encoding="utf-8") as handle:
            json.dump(split_payload, handle, indent=2, ensure_ascii=False)

    widths = [item["info"].width for item in accepted]
    heights = [item["info"].height for item in accepted]
    sizes_kb = [round(item["info"].file_size_bytes / 1024.0, 2) for item in accepted]
    attribution_statuses = Counter(row["attribution_status"] for row in licenses_rows)

    summary = {
        "project": config["project"]["name"],
        "phase": config["project"]["phase"],
        "generated_at_utc": retrieval_timestamp,
        "seed": seed,
        "target_counts": {
            "total": target_total,
            "development": dev_target,
            "candidate": cand_target,
        },
        "actual_counts": {
            "total": actual_total,
            "development": actual_dev_count,
            "candidate": actual_cand_count,
            "development_ratio": round(actual_dev_count / actual_total, 4) if actual_total else 0.0,
            "candidate_ratio": round(actual_cand_count / actual_total, 4) if actual_total else 0.0,
            "hold_count": len(hold_rows),
            "shortfall_from_200": max(0, target_total - actual_total),
        },
        "pool_statistics": pool_stats,
        "download_statistics": {
            "candidates_inspected": cursor,
            "cache_hits": cache_hits,
            "fresh_downloads": fresh_downloads,
            "rejected_counts": dict(rejection_counts),
        },
        "selected_license_distribution": dict(selected_license_counts),
        "attribution_lookup_summary": dict(attribution_statuses),
        "deduplication": {
            "phash_hash_size": hash_size,
            "phash_max_hamming_distance": phash_threshold,
            "exact_duplicates_rejected": rejection_counts.get("exact_duplicate", 0),
            "near_duplicates_rejected": rejection_counts.get("near_duplicate", 0),
            "min_cross_split_hamming_distance": min_cross_split_pair[0] if min_cross_split_pair else None,
        },
        "image_statistics": {
            "min_width": min(widths) if widths else 0,
            "max_width": max(widths) if widths else 0,
            "min_height": min(heights) if heights else 0,
            "max_height": max(heights) if heights else 0,
            "total_disk_size_mb": round(sum(sizes_kb) / 1024.0, 3),
        },
        "manifest_checksums_sha256": manifest_checksums,
        "anti_leakage_guarantees": {
            "prohibited_filters_not_used": config["dataset"]["prohibited_sampling_filters"],
            "public_manifest_contains_ground_truth": False,
            "private_annotations_directory": str(private_dir.relative_to(root)),
        },
    }

    summary_path = resolve_path(root, config["paths"]["dataset_summary_json"])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and finalize Day16-DriveSearch dataset.")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to experiment YAML config.")
    parser.add_argument(
        "--skip-flickr-lookup",
        action="store_true",
        help="Skip Flickr oEmbed author lookup (for offline runs/tests).",
    )
    args = parser.parse_args()

    summary = run_download_pipeline(config_path=args.config, skip_flickr_lookup=args.skip_flickr_lookup)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
