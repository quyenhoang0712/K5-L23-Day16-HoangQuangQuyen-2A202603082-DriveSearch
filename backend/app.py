"""Local REST interface. Only allowlisted display fields and resized images leave the store."""
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.store import PREVIEW_ID, ROOT, SOURCES, ResearchStore

app = FastAPI(title="DriveSearch", version="1.0", docs_url=None, redoc_url=None, openapi_url=None)
store = lru_cache(maxsize=1)(ResearchStore)
Source = Literal["Combined", "BDD100K", "Wikimedia Commons"]
DIST_DIR = ROOT / "frontend/dist"


def method_ok(m, db):
    if m not in db.methods:
        raise HTTPException(422, "unsupported_method")


def cutoff_ok(k, db):
    if k not in db.cutoffs:
        raise HTTPException(422, "unsupported_cutoff")


def image_ok(iid, db):
    if iid not in db.images:
        raise HTTPException(404, "unknown_image")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/info")
def info():
    db = store()
    cfg = db.config
    return {"methods": db.methods, "sources": SOURCES, "cutoffs": db.cutoffs, "primary": cfg["primary_method"],
            "queries": {lang: cfg["queries"]["primary_"+lang] for lang in ("en", "vi")},
            "stats": db.stats, "preview": PREVIEW_ID, "seed": cfg["experiment"]["seed"],
            "charts": list(db.chart_paths)}


@app.get("/api/search")
def search(q: str = Query(max_length=200), method: str = "v1", source: Source = "Combined", k: int = 10):
    db = store()
    method_ok(method, db)
    cutoff_ok(k, db)
    normalized = " ".join(q.strip().rstrip(".").casefold().split())
    if normalized not in {db.config["queries"][key].casefold() for key in ("primary_en", "primary_vi")}:
        raise HTTPException(422, "unsupported_query")
    return {"items": db.search(method, source, k)}


@app.get("/api/compare")
def compare(left: str = "v1", right: str = "hybrid_1", source: Source = "Combined", k: int = 10):
    db = store()
    for m in (left, right):
        method_ok(m, db)
    cutoff_ok(k, db)
    return db.compare(left, right, source, k)


@app.get("/api/research")
def research(source: Source = "Combined"):
    db = store()
    order = db.config["selection"]["lower_bound_k_order"]
    observed = max(db.methods, key=lambda m: tuple(db.metric(m, "Combined", k)["lower_bound"] for k in order))
    return {"observed": observed, "table": {m: {k: db.public_metric(db.metric(m, source, k)) for k in db.cutoffs}
                                            for m in db.methods}}


@app.get("/api/charts/{chart_id}")
def chart(chart_id: str):
    path = store().chart_paths.get(chart_id)
    if not path:
        raise HTTPException(404, "unknown_chart")
    return FileResponse(path, media_type="image/png")


@app.get("/api/dataset")
def dataset(source: Source = "Combined", split: Literal["all", "development", "candidate"] = "all",
            page: int = Query(default=1, ge=1)):
    db = store()
    ids = [i for i, r in db.images.items() if (source == "Combined" or db.sources[i] == source)
           and (split == "all" or r["split"] == split)]
    size = 12
    return {"total": len(ids), "pages": (len(ids)+size-1)//size, "items": [db.item(i) for i in ids[(page-1)*size:page*size]]}


@app.get("/api/images/{iid}")
def detail(iid: str, method: str | None = None):
    db = store()
    image_ok(iid, db)
    if method is not None:
        method_ok(method, db)
    return db.detail(iid, method)


@app.get("/api/media/{iid}")
def media(iid: str, size: Literal["thumb", "detail"] = "thumb"):
    db = store()
    image_ok(iid, db)
    try:
        data = db.jpeg(iid, size)
    except OSError as exc:
        raise HTTPException(404, "image_unavailable") from exc
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


if (DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=DIST_DIR / "assets"), name="assets")


@app.get("/")
def spa_index():
    index_file = DIST_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(404, "frontend_not_built")
    return FileResponse(index_file, media_type="text/html")
