"""Integration tests for Phase 6 DriveSearch FastAPI backend & research store."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import app

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_info_and_research_match_official_artifacts() -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    info_res = client.get("/api/info")
    assert info_res.status_code == 200
    info = info_res.json()

    assert info["primary"] == "v1"
    assert info["methods"] == ["v1", "v2", "v3", "v4", "prompt_4", "hybrid_1"]
    assert info["sources"] == ["Combined", "BDD100K", "Wikimedia Commons"]
    assert info["cutoffs"] == [5, 10, 20]
    assert info["seed"] == 82
    assert len(info["charts"]) == 7

    stats = info["stats"]
    assert stats == {
        "total": 200,
        "development": 40,
        "candidate": 160,
        "reviewed": 89,
        "pending": 71,
        "verified": 200,
        "detections": 1735,
        "methods": 6,
    }

    official_metrics = json.loads((ROOT / "results/candidate/candidate_metrics.json").read_text(encoding="utf-8"))
    for source in ("Combined", "BDD100K", "Wikimedia Commons"):
        res = client.get("/api/research", params={"source": source})
        assert res.status_code == 200
        payload = res.json()
        assert payload["observed"] == "hybrid_1"
        for method in info["methods"]:
            for k in (5, 10, 20):
                expected = official_metrics["domains"][source]["methods"][method]["metrics"][f"P@{k}"]
                actual = payload["table"][method][str(k)]
                assert actual["precision"] == expected["precision"]
                assert actual["lower_bound"] == expected["lower_bound"]
                assert actual["upper_bound"] == expected["upper_bound"]
                assert actual["positives"] == expected["positives"]
                assert actual["uncertain"] == expected["uncertain"]


def test_search_methods_cutoffs_bilingual_queries_and_validation() -> None:
    en_res = client.get(
        "/api/search",
        params={"q": "A person next to a car", "method": "v1", "source": "Combined", "k": 10},
    )
    vi_res = client.get(
        "/api/search",
        params={"q": "Người ở cạnh ô tô", "method": "v1", "source": "Combined", "k": 10},
    )
    assert en_res.status_code == 200
    assert vi_res.status_code == 200
    assert en_res.json() == vi_res.json()
    assert len(en_res.json()["items"]) == 10

    for item in en_res.json()["items"]:
        assert "relevance_label" not in item
        assert "reviewer_notes" not in item

    for method in ("v1", "v2", "v3", "v4", "prompt_4", "hybrid_1"):
        for k in (5, 10, 20):
            r = client.get(
                "/api/search",
                params={"q": "A person next to a car", "method": method, "source": "BDD100K", "k": k},
            )
            assert r.status_code == 200
            items = r.json()["items"]
            assert len(items) == k
            assert all(x["source"] == "BDD100K" for x in items)

    assert client.get("/api/search", params={"q": "something invalid", "method": "v1"}).status_code == 422
    assert client.get("/api/search", params={"q": "A person next to a car", "method": "bad"}).status_code == 422
    assert client.get("/api/search", params={"q": "A person next to a car", "k": 7}).status_code == 422


def test_compare_dataset_charts_images_and_media() -> None:
    cmp_res = client.get(
        "/api/compare",
        params={"left": "v1", "right": "hybrid_1", "source": "Combined", "k": 10},
    )
    assert cmp_res.status_code == 200
    cmp_data = cmp_res.json()
    assert cmp_data["left"]["precision"] == 0.7
    assert cmp_data["right"]["precision"] == 0.8
    assert cmp_data["change"]["delta_pp_min"] == 10.0
    assert len(cmp_data["left_items"]) == 10
    assert len(cmp_data["right_items"]) == 10

    ds_all = client.get("/api/dataset", params={"source": "Combined", "split": "all", "page": 1}).json()
    assert ds_all["total"] == 200
    assert len(ds_all["items"]) == 12

    ds_dev = client.get("/api/dataset", params={"source": "Combined", "split": "development", "page": 1}).json()
    assert ds_dev["total"] == 40

    ds_cand = client.get("/api/dataset", params={"source": "BDD100K", "split": "candidate", "page": 1}).json()
    assert ds_cand["total"] == 80

    sample_id = cmp_data["left_items"][0]["id"]
    detail = client.get(f"/api/images/{sample_id}", params={"method": "v1"})
    assert detail.status_code == 200
    d_json = detail.json()
    assert d_json["id"] == sample_id
    assert isinstance(d_json["detections"], list)
    assert "relevance_label" not in d_json

    media_thumb = client.get(f"/api/media/{sample_id}", params={"size": "thumb"})
    assert media_thumb.status_code == 200
    assert media_thumb.headers["content-type"] == "image/jpeg"
    assert len(media_thumb.content) > 100

    chart = client.get("/api/charts/01_candidate_precision")
    assert chart.status_code == 200
    assert chart.headers["content-type"] == "image/png"
    assert client.get("/api/charts/does_not_exist").status_code == 404
