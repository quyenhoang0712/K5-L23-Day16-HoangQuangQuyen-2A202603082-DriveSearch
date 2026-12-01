"""Phase 5. Analyze the six frozen rankings and the existing development activation audit."""

import csv
import json
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from src.candidate_evaluation import (
    CANDIDATE_METHOD_ORDER,
    _validate_locked_config_contract,
    candidate_precision_at_k,
    load_verified_parameter_lock,
)
from src.evaluate_development import CATEGORIES, normalize_review_label, read_csv
from src.precision_change import change_from_counts
from src.utils import compute_sha256, load_config

ROOT = Path(__file__).resolve().parents[1]
METHODS = tuple(CANDIDATE_METHOD_ORDER)
NAMES = {
    "v1": "V1 Class",
    "v2": "V2 CLIP",
    "v3": "V3 Spatial",
    "v4": "V4 Hybrid",
    "prompt_4": "Prompt 4",
    "hybrid_1": "Hybrid 1",
}
KS = (5, 10, 20)
DOMAINS = ("Combined", "BDD100K", "Wikimedia Commons")
PAIRS = (("A", "v1", "hybrid_1"), ("B", "v2", "prompt_4"), ("C", "v4", "hybrid_1"), ("D", "v1", "v3"))
METRIC_FIELDS = (
    "k",
    "precision",
    "lower_bound",
    "upper_bound",
    "status",
    "positives",
    "uncertain",
    "outside_scope",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(value, message):
    if not value:
        raise ValueError(message)


def verify_receipt(path, metrics, review_rows, pool):
    history = path.parent / "history"
    receipt = read_json(history / "human_confirmation_record.json")
    digest = compute_sha256(path)
    check(
        receipt == metrics["human_verification"]
        and receipt["verification_status"] == "HUMAN_VERIFIED"
        and receipt["final_candidate_review_sha256"] == digest == metrics["candidate_review_sha256"],
        "Candidate review and recorded human confirmation do not match",
    )
    for filename, key in (
        ("candidate_review_initial_pending.csv", "initial_candidate_review_sha256"),
        ("candidate_ai_review_initial.csv", "initial_candidate_ai_review_sha256"),
    ):
        check(compute_sha256(history / filename) == receipt[key], f"History checksum mismatch: {filename}")
    original = read_csv(history / "candidate_review_initial_pending.csv")
    proposals = read_csv(history / "candidate_ai_review_initial.csv")
    check(
        len(original) == len(review_rows)
        and {r["image_id"] for r in original} == {r["image_id"] for r in review_rows}
        and all(normalize_review_label(r) == "pending" for r in original)
        and len(proposals) == len(pool)
        and {r["image_id"] for r in proposals} == pool,
        "Unexpected initial review or AI-assisted pool",
    )
    reviewed = {r["image_id"] for r in review_rows if normalize_review_label(r) != "pending"}
    check(
        all(str(receipt[k]).strip() for k in ("reviewer_name", "reviewer_id", "confirmed_at_utc")),
        "Missing recorded reviewer or confirmation date",
    )
    prefix = f"HUMAN_VERIFIED | Reviewer: {receipt['reviewer_name']} | MSHV: {receipt['reviewer_id']} | "
    check(
        len(review_rows) == receipt["total_candidate_pool"]
        and reviewed == pool
        and len(reviewed) == receipt["confirmed_count"]
        and len(review_rows) - len(reviewed) == receipt["pending_non_pooled_count"],
        "Recorded review coverage differs from the ranking pool",
    )
    check(
        all(r["reviewer_notes"].startswith(prefix) == (r["image_id"] in reviewed) for r in review_rows),
        "Row attribution does not match the confirmed pool",
    )


def load_study(root):
    cfg_path = root / "configs/search_locked.yaml"
    cfg = load_config(cfg_path)
    paths = cfg["paths"]
    lock_path = root / paths["parameter_lock_json"]
    lock = load_verified_parameter_lock(lock_path, cfg_path)
    hashes = _validate_locked_config_contract(cfg, root)
    for key, expected in lock["verified_input_sha256"].items():
        actual = hashes[key] if key in hashes else compute_sha256(root / key)
        check(actual == expected, f"Locked input mismatch: {key}")

    cand_dir = root / paths["candidate_results_dir"]
    cand = read_json(cand_dir / "candidate_metrics.json")
    summary = read_json(cand_dir / "ranking_summary.json")
    dev = read_json(root / cfg["controls"]["phase43_metrics"])
    check(
        cand["parameter_lock_sha256"] == summary["parameter_lock_sha256"] == compute_sha256(lock_path)
        and summary["config_sha256"] == compute_sha256(cfg_path)
        and summary["manifest_sha256"] == dev["manifest_sha256"] == lock["manifest_sha256"]
        and cand["primary_method"] == summary["primary_method"] == lock["primary_method"] == "v1"
        and cand["evaluation_scope"] == "POOLED_TOP_20_CROSS_DOMAIN"
        and cand["evaluation_source"] == paths["candidate_review_csv"]
        and cand["parameters_locked"] is summary["parameters_locked"] is True
        and cand["recall_and_map_status"] == "PROHIBITED_WITHOUT_FULL_160_GROUND_TRUTH"
        and lock["phase43_draft_sha256"] == compute_sha256(root / lock["phase43_draft_path"])
        and lock["phase43_metrics_sha256"] == compute_sha256(root / cfg["controls"]["phase43_metrics"])
        and lock["user_confirmation"]["confirmed"] is True,
        "Evaluation lineage or scope mismatch",
    )
    split_rows = read_csv(root / paths["split_manifest_csv"])
    sources = {
        s: {r["image_id"]: r["dataset_source"] for r in split_rows if r["split"] == s}
        for s in ("development", "candidate")
    }
    review_paths = {
        "development": root / paths["development_review_csv"],
        "candidate": root / paths["candidate_review_csv"],
    }
    reviews = {}
    labels = {}
    for split, path in review_paths.items():
        rows = read_csv(path)
        reviews[split] = {r["image_id"]: r for r in rows}
        check(
            len(rows) == len(reviews[split]) and reviews[split].keys() == sources[split].keys(),
            f"Review IDs differ from {split} manifest",
        )
        labels[split] = {i: normalize_review_label(r) for i, r in reviews[split].items()}
    check(compute_sha256(review_paths["development"]) == dev["review_sha256"], "Development review checksum")
    ranks = {"candidate": {}, "development": dev["rankings"]}
    for method in METHODS:
        p = cand_dir / f"ranking_{method}.csv"
        check(
            compute_sha256(p) == summary["ranking_csv_sha256"][p.name], f"Ranking checksum mismatch: {p.name}"
        )
        rows = read_csv(p)
        check(
            len(rows) == len(sources["candidate"])
            and {r["image_id"] for r in rows} == sources["candidate"].keys()
            and all(int(r["rank"]) == j and r["split"] == "candidate" for j, r in enumerate(rows, 1)),
            f"Damaged candidate ranking: {method}",
        )
        ranks["candidate"][method] = rows
    pool = set()
    slices = {}
    cells = {}
    for split, report in (("development", dev), ("candidate", cand)):
        for domain in DOMAINS:
            section = report["domains"][domain]
            counts = Counter(
                labels[split][i] for i, source in sources[split].items() if domain in ("Combined", source)
            )
            declared = section["counts" if split == "development" else "review_counts"]
            check(
                all(declared[k] == counts[k] for k in CATEGORIES), f"Source totals mismatch: {split}/{domain}"
            )
            for method in METHODS:
                ids = [
                    r["image_id"]
                    for r in ranks[split][method]
                    if domain in ("Combined", sources[split][r["image_id"]])
                ]
                check(
                    len(ids) == len(set(ids)) == sum(counts.values()),
                    f"Ranking coverage: {split}/{domain}/{method}",
                )
                for k in KS:
                    key = (split, domain, method, k)
                    sl = ids[:k]
                    value = section["methods"][method]["metrics"][f"P@{k}"]
                    rebuilt = candidate_precision_at_k(ids, labels[split], sources[split], k)
                    check(
                        all(rebuilt[field] == value[field] for field in METRIC_FIELDS),
                        f"Stored metric disagrees with labels: {key}",
                    )
                    cells[key], slices[key] = value, sl
                    if split == "candidate":
                        pool.update(sl)
    verify_receipt(review_paths["candidate"], cand, reviews["candidate"].values(), pool)
    combined = set().union(*(slices["candidate", "Combined", method, 20] for method in METHODS))
    coverage = cand["pooled_top20_status"]
    recorded_pool = summary["pooled_top_20_counts"]
    check(
        len(combined)
        == recorded_pool["combined_unique_images"]
        == coverage["combined_required"]
        == coverage["combined_reviewed"]
        and len(pool)
        == recorded_pool["cross_domain_unique_images"]
        == coverage["cross_domain_required"]
        == coverage["cross_domain_reviewed"]
        and len(sources["candidate"])
        == recorded_pool["full_candidate_images"]
        == summary["num_candidate_images"],
        "Candidate pool totals disagree",
    )
    for method, pair in dev["architecture_audit"]["paired_results"].items():
        ids = [r["image_id"] for r in pair["quickgelu_ranking"]]
        check(
            len(ids) == len(set(ids)) and set(ids) == sources["development"].keys(),
            f"QuickGELU coverage: {method}",
        )
        for k in KS:
            key = ("development", "Combined", method + "_quickgelu", k)
            cells[key] = pair["quickgelu_metrics"][f"P@{k}"]
            rebuilt = candidate_precision_at_k(ids, labels["development"], sources["development"], k)
            check(
                all(rebuilt[f] == cells[key][f] for f in METRIC_FIELDS),
                f"QuickGELU metric mismatch: {method}/{k}",
            )
            slices[key] = ids[:k]
    return cfg, cand, ranks, reviews, labels, sources, cells, slices


def paired_change(before_ids, after_ids, labels):
    """Sharp bounds from shared uncertainty assignments, with both slices at the same K."""
    a, b = set(before_ids), set(after_ids)
    k = len(before_ids)
    check(k and k == len(after_ids) == len(a) == len(b), "Expected equal K and unique IDs")
    check(
        all(labels[i] in ("positive", "negative", "uncertain", "outside_scope") for i in a | b),
        "Pending entry in comparison",
    )
    positives = [sum(labels[i] == "positive" for i in group) for group in (a, b)]
    only_a, only_b, shared = (sum(labels[i] == "uncertain" for i in group) for group in (a - b, b - a, a & b))
    return change_from_counts(k, *positives, only_a, only_b, shared)



def comparisons(cells, slices, labels):
    merged = {**labels["candidate"], **labels["development"]}
    check(labels["candidate"].keys().isdisjoint(labels["development"]), "Splits overlap")
    pairs = []
    for split, domain, (comparison, a, b), k in product(labels, DOMAINS, PAIRS, KS):
        pairs.append((comparison, (split, domain, a, k), (split, domain, b, k)))
    for domain, m, k in product(DOMAINS, METHODS, KS):
        pairs.append(("E", ("development", domain, m, k), ("candidate", domain, m, k)))
    for m, k in product(("v2", "prompt_4", "v4"), KS):
        pairs.append(
            ("F", ("development", "Combined", m, k), ("development", "Combined", m + "_quickgelu", k))
        )
    rows = []
    for comparison, a, b in pairs:
        row = {
            "contrast": comparison,
            "domain": a[1],
            "k": a[3],
            "from_split": a[0],
            "from_method": a[2],
            "to_split": b[0],
            "to_method": b[2],
        }
        for prefix, key in (("from", a), ("to", b)):
            for field in ("precision", "lower_bound", "upper_bound", "status"):
                row[f"{prefix}_{field}"] = cells[key][field]
        rows.append({**row, **paired_change(slices[a], slices[b], merged)})
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# Qualitative selections from inspection of original frames, recorded labels and detector outputs.
# Hypotheses explain possible mechanisms only. These strings never feed retrieval or review.
CASES = [
    (
        "candidate",
        "wiki_88416071",
        "v3",
        "negative",
        "Separation and occlusion",
        "Foreground pedestrian crosses an open lane. Signs and poles partially obscure the background sidewalk.",
        "Projected overlap of unrelated boxes may explain the high spatial score.",
    ),
    (
        "candidate",
        "wiki_133266521",
        "prompt_4",
        "negative",
        "Small car; missing detection",
        "A person is visible near the curb. The review records a tiny distant blue car. YOLO returned zero cars.",
        "The street framing may support the semantic query even when the objects are separated.",
    ),
    (
        "candidate",
        "a463a36f-d81ea37e",
        "v2",
        "negative",
        "Driving context",
        "Windshield view of cars on a wet road. The review records no visible person. YOLO found six cars.",
        "Whole-image traffic cues may explain the original prompt's high similarity.",
    ),
    (
        "candidate",
        "wiki_3825340",
        "hybrid_1",
        "negative",
        "Cyclists across a barrier",
        "Cyclists are on a path separated by fencing from background vehicles. YOLO recorded both target classes.",
        "One projected person/car pairing could receive a high score across the barrier.",
    ),
    (
        "candidate",
        "wiki_84540226",
        "v3",
        "uncertain",
        "Perspective ambiguity",
        "The barrier and a vehicle appear behind pedestrians at the crossing. The reviewer could not resolve the depth gap.",
        "A 2D box score cannot establish the physical gap.",
    ),
    (
        "candidate",
        "a91b7555-00000770",
        "prompt_4",
        "uncertain",
        "Distant pedestrian",
        "The review describes a tiny, blurry figure near the far intersection. YOLO found eleven cars and zero people.",
        "Small image scale is a possible explanation for the missing person detection.",
    ),
    (
        "candidate",
        "wiki_146431746",
        "v2",
        "positive",
        "Scooter rider beside a car",
        "A helmeted rider is alongside the front of the car. The confirmed label is Positive.",
        "The original text may underrepresent a rider as an instance of a person beside a car.",
    ),
    (
        "development",
        "wiki_38359413",
        "v3",
        "positive",
        "Missing car detection",
        "The review records both classes and adjacency. Saved detections include people, a bus and a truck, with zero cars.",
        "The missing car class prevents V3 from scoring a pair. The object-level cause of the miss is unknown.",
    ),
]


def error_cases(ranks, reviews, labels, sources):
    out = []
    for split, iid, method, expected, category, fact, hypothesis in CASES:
        label = labels[split][iid]
        check(label == expected, f"Stored case changed, re-inspect {iid}")
        rows = ranks[split][method]
        pos = next(j for j, r in enumerate(rows, 1) if r["image_id"] == iid)
        outcome = {
            "negative": "negative in Top-20",
            "uncertain": "unresolved in Top-20",
            "positive": "positive below Top-20",
        }[label]
        check((pos > 20) == (label == "positive"), f"Re-inspect case rank: {iid}")
        out.append(
            {
                "split": split,
                "source": sources[split][iid],
                "image_id": iid,
                "relevance": label,
                "method": method,
                "combined_rank": pos,
                "score": rows[pos - 1]["score"],
                "outcome": outcome,
                "theme": category,
                "observed_evidence": fact,
                "interpretation": hypothesis,
                "relative_path": reviews[split][iid]["relative_path"],
            }
        )
    return out


def negative_composition(ranks, review, labels):
    result = {}
    for method, rows in ranks.items():
        counts = Counter()
        for row in rows[:20]:
            i = row["image_id"]
            if labels[i] == "negative":
                r = review[i]
                key = (r["visual_person_present"], r["visual_car_present"])
                counts[
                    {
                        ("1", "1"): "Both visible",
                        ("0", "1"): "Car only",
                        ("1", "0"): "Person only",
                        ("0", "0"): "Neither visible",
                    }.get(key, "Unspecified")
                ] += 1
        result[method] = counts
    return result


def run(root=ROOT):
    from src.ablation_figures import render_charts, render_sheets

    cfg, cand, ranks, reviews, labels, sources, cells, slices = load_study(root)
    changes = comparisons(cells, slices, labels)
    errors = error_cases(ranks, reviews, labels, sources)
    negatives = negative_composition(ranks["candidate"], reviews["candidate"], labels["candidate"])
    out = root / "results/ablation"
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as directory:
        stage = Path(directory)
        write_csv(stage / "ablation_summary.csv", changes)
        write_csv(stage / "error_analysis.csv", errors)
        render_charts(stage / "charts", cells, negatives)
        render_sheets(root, stage / "contact_sheets", errors)
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                dest = out / p.relative_to(stage)
                dest.parent.mkdir(exist_ok=True)
                p.replace(dest)
    order = cfg["selection"]["lower_bound_k_order"]
    observed = max(
        METHODS, key=lambda m: tuple(cells["candidate", "Combined", m, k]["lower_bound"] for k in order)
    )
    print("Locked primary:", cfg["primary_method"], "| Observed Combined candidate leader:", observed)
    for row in changes:
        if row["contrast"] == "A" and row["to_split"] == "candidate" and row["domain"] == "Combined":
            print(
                f"P@{row['k']}: {row['from_precision']:.2f} -> {row['to_precision']:.2f}, "
                f"{row['delta_pp_min']:+.1f} pp ({row['relative_pct_min']:+.2f}%)"
            )
    print(
        "Verified pool:",
        cand["pooled_top20_status"],
        "| Comparisons:",
        len(changes),
        "| Illustrated cases:",
        len(errors),
    )


if __name__ == "__main__":
    run()
