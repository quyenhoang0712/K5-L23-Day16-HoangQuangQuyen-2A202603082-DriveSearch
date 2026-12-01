"""Read-only projections of the locked research artifacts for the local web application."""
import csv
import html
import json
import re
from functools import cached_property, lru_cache
from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore

from PIL import Image

from src.precision_change import change_from_counts
from src.utils import compute_sha256, load_config

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("Combined", "BDD100K", "Wikimedia Commons")
# Representative BDD camera frame for the explorer header.
PREVIEW_ID = "88f4c632-814836e0"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def clean_text(value):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", value)).split())


class ResearchStore:
    def __init__(self, root=ROOT):
        self.root = root
        cfg_path = root / "configs/search_locked.yaml"
        self.config = load_config(cfg_path)
        paths = self.config["paths"]
        lock_path = root / paths["parameter_lock_json"]
        lock = read_json(lock_path)
        folder = root / paths["candidate_results_dir"]
        receipt = read_json(folder / "ranking_summary.json")
        self.metrics = read_json(folder / "candidate_metrics.json")
        if not (lock["parameters_locked"] and receipt["parameters_locked"] and self.metrics["parameters_locked"]
                and compute_sha256(cfg_path) == lock["config_sha256"] == receipt["config_sha256"]
                and compute_sha256(lock_path) == self.metrics["parameter_lock_sha256"] == receipt["parameter_lock_sha256"]
                and compute_sha256(root / paths["manifest_csv"]) == lock["manifest_sha256"] == receipt["manifest_sha256"]):
            raise ValueError("Locked artifact verification failed")
        self.methods = self.config["controls"]["registered_order"]
        self.cutoffs = self.config["experiment"]["top_k_values"]
        self.images = {r["image_id"]: r for r in rows(root / paths["manifest_csv"])}
        self.sources = {r["image_id"]: r["dataset_source"] for r in rows(root / paths["split_manifest_csv"])}
        self.licenses = {r["image_id"]: r for r in rows(root / "data/metadata/licenses.csv")}
        self.provenance = {r["image_id"]: r["provenance_status"] for r in rows(root / "data/metadata/provenance.csv")}
        self.ranks = {}
        self.rank_by_id = {}
        for method in self.methods:
            path = folder / f"ranking_{method}.csv"
            if compute_sha256(path) != receipt["ranking_csv_sha256"][path.name]:
                raise ValueError("Ranking verification failed")
            self.ranks[method] = rows(path)
            self.rank_by_id[method] = {r["image_id"]: r for r in self.ranks[method]}
        self.chart_paths = {p.stem: p for p in sorted((root / "results/ablation/charts").glob("*.png"))}
        self.decoders = BoundedSemaphore(2)

    @cached_property
    def detections(self):
        data = read_json(self.root / self.config["paths"]["detections_json"])
        return {r["image_id"]: r["detections"] for r in data["records"]}

    @cached_property
    def stats(self):
        counts = read_json(self.root / "results/dataset_summary.json")["actual_counts"]
        features = read_json(self.root / "results/feature_summary.json")
        prov = read_json(self.root / "results/provenance_verification.json")
        return {**{k: counts[k] for k in ("total", "development", "candidate")},
                "reviewed": self.metrics["pooled_top20_status"]["cross_domain_reviewed"],
                "pending": self.metrics["domains"]["Combined"]["review_counts"]["pending"],
                "verified": prov["overall_status_counts"]["VERIFIED_OFFICIAL"],
                "detections": features["yolo"]["total_detections"], "methods": len(self.methods)}

    def item(self, iid):
        r = self.images[iid]
        return {"id": iid, "source": self.sources[iid], "split": r["split"], "license": r["license_short"],
                "provenance": self.provenance[iid], "width": int(r["width"]), "height": int(r["height"])}

    def search(self, method, source, k):
        found = []
        for r in self.ranks[method]:
            iid = r["image_id"]
            if source != "Combined" and self.sources[iid] != source:
                continue
            found.append({**self.item(iid), "rank": len(found)+1, "combined_rank": int(r["rank"]),
                          "score": float(r["score"]), "method": method})
            if len(found) == k:
                break
        return found

    def detail(self, iid, method=None):
        r = self.images[iid]
        lic = self.licenses[iid]
        rank = self.rank_by_id.get(method, {}).get(iid, {})
        return {**self.item(iid), "author": clean_text(lic["author_name"]),
                "source_url": lic["source_page_url"] if self.sources[iid] == "Wikimedia Commons" else r["source_url"],
                "license_url": lic["license_url"], "size_bytes": int(r["file_size_bytes"]),
                "detections": [{"name": d["class_name"], "confidence": d["confidence"], "box": d["bbox_xyxyn"]}
                               for d in self.detections[iid]],
                "spatial": float(rank["spatial_score"]) if rank.get("spatial_score") else None}

    def metric(self, method, source, k):
        return self.metrics["domains"][source]["methods"][method]["metrics"][f"P@{k}"]

    @staticmethod
    def public_metric(m):
        return {key: m[key] for key in ("precision", "lower_bound", "upper_bound", "positives", "uncertain")}

    def compare(self, left, right, source, k):
        before, after = (self.metric(m, source, k) for m in (left, right))
        old, new = (set(m.get("uncertain_top_k_ids", [])) for m in (before, after))
        change = change_from_counts(k, before["positives"], after["positives"], len(old-new), len(new-old), len(old&new))
        return {"left": self.public_metric(before), "right": self.public_metric(after), "change": change,
                "left_items": self.search(left, source, k), "right_items": self.search(right, source, k)}

    @lru_cache(maxsize=48)
    def jpeg(self, iid, size):
        path = self.root / self.images[iid]["relative_path"]
        limit = 640 if size == "thumb" else 1600
        with self.decoders, Image.open(path) as im:
            im.draft("RGB", (limit, limit))
            im.thumbnail((limit, limit), Image.Resampling.LANCZOS)
            data = BytesIO()
            im.convert("RGB").save(data, format="JPEG", quality=84)
            return data.getvalue()
