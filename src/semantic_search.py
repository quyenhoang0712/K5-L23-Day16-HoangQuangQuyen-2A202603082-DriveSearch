"""V2 CLIP Semantic Search for Day16-DriveSearch.

Supports explicit Vietnamese-to-English query mapping (without claiming native
Vietnamese understanding by OpenAI CLIP), encodes the resolved English query,
caches text embeddings locally, and ranks images by cosine similarity.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.class_search import build_seed_tie_ranks
from src.extract_clip import cosine_similarity, encode_text_queries, l2_normalize


def resolve_query_text(
    query: str,
    vi_to_en_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Map supported Vietnamese queries to an explicit English prompt."""
    cleaned = " ".join(query.strip().split())
    mapping = vi_to_en_mapping or {}

    if cleaned in mapping:
        resolved = mapping[cleaned]
        return {
            "original_query": query,
            "resolved_english_query": resolved,
            "was_mapped_from_vi": True,
            "mapping_note": f"Explicitly mapped Vietnamese query '{cleaned}' -> '{resolved}'.",
        }

    lowered_map = {k.lower(): v for k, v in mapping.items()}
    if cleaned.lower() in lowered_map:
        resolved = lowered_map[cleaned.lower()]
        return {
            "original_query": query,
            "resolved_english_query": resolved,
            "was_mapped_from_vi": True,
            "mapping_note": f"Explicitly mapped Vietnamese query '{cleaned}' -> '{resolved}'.",
        }

    return {
        "original_query": query,
        "resolved_english_query": cleaned,
        "was_mapped_from_vi": False,
        "mapping_note": "Used English query directly.",
    }


def resolve_retrieval_query(query: str, queries: dict[str, Any]) -> dict[str, Any]:
    """Resolve the research query, then apply any registered semantic prompt."""
    info = resolve_query_text(query, queries.get("vi_to_en_mapping"))
    english = info["resolved_english_query"]
    return {**info, "clip_prompt": queries.get("semantic_prompts", {}).get(english, english)}


def get_cached_text_embedding(
    english_query: str,
    cache_npz_path: Path,
    model_name: str = "ViT-B-32",
    pretrained: str = "openai",
) -> np.ndarray:
    """Encode an English query with CLIP and cache the L2-normalized embedding locally."""
    cache_key = f"{model_name}::{pretrained}::{english_query}"
    meta_path = cache_npz_path.with_suffix(".meta.json")
    cache_vectors: dict[str, np.ndarray] = {}
    key_index: dict[str, str] = {}

    if cache_npz_path.is_file() and meta_path.is_file():
        try:
            key_index = json.loads(meta_path.read_text(encoding="utf-8"))
            data = np.load(cache_npz_path)
            cache_vectors = {k: data[k].astype(np.float32) for k in data.files}
            if cache_key in key_index and key_index[cache_key] in cache_vectors:
                vec = cache_vectors[key_index[cache_key]]
                if vec.shape == (1, 512) and np.isfinite(vec).all():
                    return l2_normalize(vec)
        except Exception:
            cache_vectors = {}
            key_index = {}

    vec = encode_text_queries([english_query], model_name=model_name, pretrained=pretrained)
    slot_id = f"q_{len(key_index)}"
    key_index[cache_key] = slot_id
    cache_vectors[slot_id] = vec.astype(np.float32)

    cache_npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = cache_npz_path.with_name(cache_npz_path.stem + ".tmp.npz")
    np.savez(tmp_npz, **cache_vectors)
    tmp_npz.replace(cache_npz_path)
    meta_path.write_text(json.dumps(key_index, indent=2, ensure_ascii=False), encoding="utf-8")
    return vec


def rank_semantic_search(
    records: list[dict[str, Any]],
    image_embeddings: np.ndarray,
    text_embedding: np.ndarray,
    seed: int = 82,
) -> list[dict[str, Any]]:
    """Rank split images by CLIP cosine similarity descending."""
    if len(records) != image_embeddings.shape[0]:
        raise ValueError(
            f"Record count {len(records)} does not match embedding rows {image_embeddings.shape[0]}"
        )

    sims = cosine_similarity(image_embeddings, text_embedding).reshape(-1)
    if not np.isfinite(sims).all():
        raise ValueError("Non-finite cosine similarities encountered in V2 semantic search")

    tie_ranks = build_seed_tie_ranks([str(r["image_id"]) for r in records], seed=seed)
    scored: list[dict[str, Any]] = []
    for rec, sim_val in zip(records, sims):
        img_id = str(rec["image_id"])
        score = float(sim_val)
        if not math.isfinite(score):
            raise ValueError(f"Non-finite V2 score for image_id={img_id}")
        scored.append(
            {
                "image_id": img_id,
                "file_name": rec["file_name"],
                "relative_path": rec["relative_path"],
                "split": rec["split"],
                "score": round(score, 6),
                "cosine_similarity": round(score, 6),
                "_tie_rank": tie_ranks[img_id],
            }
        )

    scored.sort(key=lambda item: (-item["score"], item["_tie_rank"], item["image_id"]))

    results: list[dict[str, Any]] = []
    for rank, item in enumerate(scored, start=1):
        item.pop("_tie_rank", None)
        results.append({"rank": rank, **item})
    return results
