"""The search API (text, photo, "more like this", uploads) and the website in site/.

Run locally: uv run semantic-image  ->  http://localhost:8000
"""
import hashlib
import ipaddress
import os
import secrets
import socket
import time
import uuid
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlparse

import requests
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

from semantic_image import encoder, index
from semantic_image.rewrite import rewrite

SITE_DIR = Path(__file__).resolve().parents[2] / "site"  # the website (also published to GitHub Pages)
UPLOAD_DIR = Path("data/uploads")  # photos users add with /ingest
MAX_BYTES = 10 * 1024 * 1024
MAX_FILES = 20
FORMATS = {"JPEG", "PNG", "WEBP", "GIF"}  # formats every browser can show

# Which index to search. "mclip" is the best system from the paper: rewrite + filter boost on multilingual CLIP.
ENCODERS = {"clip": ({}, index.COLLECTION), "mclip": (encoder.MCLIP, index.MCLIP_COLLECTION)}
MODEL, COLLECTION = ENCODERS[os.getenv("SEARCH_ENCODER", "mclip")]

BROWSER_HEADERS = {  # some image hosts refuse requests that don't look like a browser
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "image/avif,image/webp,image/png,image/*,*/*;q=0.8",
}


@asynccontextmanager
async def lifespan(app):
    encoder.load(**MODEL)  # load the model once, not on the first request
    index.vocab()
    index.ensure_indexes(COLLECTION)
    yield


app = FastAPI(title="Semantic Image Search", lifespan=lifespan)

# The GitHub Pages site calls this API from another origin, e.g. ALLOWED_ORIGINS=https://user.github.io
if origins := [origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "").split(",") if origin.strip()]:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["X-Ingest-Token"])


# ---------------------------------------------------------------------------------------------------------------
# Helpers


def _results(hits):
    return [{"id": str(hit.id), "score": round(hit.score, 4), **hit.payload} for hit in hits]


def _open_image(data: bytes) -> Image.Image:
    """Decode an uploaded or downloaded image, refusing anything too big or not a normal image."""
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Image larger than {MAX_BYTES // 2**20} MB")
    try:
        image = Image.open(BytesIO(data))
        image.load()
    except (OSError, Image.DecompressionBombError):
        raise HTTPException(415, "Not a readable image")
    if image.format not in FORMATS:
        raise HTTPException(415, f"Unsupported image format; use one of {sorted(FORMATS)}")
    return image


def _fetch(url: str) -> bytes:
    """Download an image URL. Only public hosts are allowed, so the server can't be used to reach internal addresses."""
    url = parse_qs(urlparse(url).query).get("imgurl", [url])[0]  # unwrap Google Images result links
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(400, "Give an http(s) image URL")
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parsed.hostname, None)}
    except socket.gaierror:
        raise HTTPException(400, "Unknown host")
    if not all(ipaddress.ip_address(address).is_global for address in addresses):
        raise HTTPException(400, "URL must point to a public host")
    try:
        response = requests.get(url, headers=BROWSER_HEADERS, timeout=15, stream=True, allow_redirects=False)
    except requests.RequestException:
        raise HTTPException(400, "Could not download that URL")
    if not response.ok:
        raise HTTPException(400, f"URL returned HTTP {response.status_code}")
    if not response.headers.get("Content-Type", "").startswith("image"):
        raise HTTPException(400, "That link is a web page, not an image. Right-click the image and choose 'Copy image address'.")
    return response.raw.read(MAX_BYTES + 1, decode_content=True)


def _save_upload(data: bytes, name: str) -> str:
    """Store an uploaded photo under a server-chosen name (never the client's filename) and return its URL."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    (UPLOAD_DIR / name).write_bytes(data)
    return f"/uploads/{name}"


# ---------------------------------------------------------------------------------------------------------------
# API


@app.get("/health")
def health():
    return {"status": "ok", "uploads": bool(os.getenv("INGEST_TOKEN"))}


@app.get("/search")
def search_text(
    q: str = Query(min_length=1, max_length=300),
    k: int = Query(12, ge=1, le=50),
    rewrite_query: bool = Query(True, alias="rewrite"),
    filters: Literal["boost", "soft", "hard", "off"] = "boost",
    product_type: str | None = None,
    color: str | None = None,
    country: str | None = None,
    brand: str | None = None,
    source: str | None = None,
):
    """Text search in any language.

    The LLM turns the query into an English caption plus detected filters. Detected filters are used as
    `filters`: boost (re-rank, the default), soft or hard (pre-filter), or off. Explicit filter parameters
    (product_type, color, ...) always apply.
    """
    t0 = time.perf_counter()
    caption, detected = rewrite(q, index.vocab()) if rewrite_query else (q, {})
    t1 = time.perf_counter()
    vector = encoder.embed_text(caption, **MODEL)
    t2 = time.perf_counter()
    required = {"product_type": product_type, "color": color, "country": country, "brand": brand, "source": source}
    if filters == "boost":
        hits = index.search_boosted(vector, k, filters=detected, required=required, collection=COLLECTION)
    else:
        hits = index.search(vector, k, filters=None if filters == "off" else detected, soft=filters == "soft", required=required, collection=COLLECTION)
    t3 = time.perf_counter()
    ms = lambda start, end: round((end - start) * 1000, 1)  # noqa: E731
    return {
        "query": q,
        "caption": caption,
        "filters": detected,
        "timings_ms": {"rewrite": ms(t0, t1), "embed": ms(t1, t2), "search": ms(t2, t3)},
        "results": _results(hits),
    }


@app.post("/search/image")
def search_image(file: UploadFile | None = File(None), url: str | None = Form(None), k: int = Form(12, ge=1, le=50)):
    """Search with a photo: an uploaded or pasted file, or an image URL."""
    if file is None and not url:
        raise HTTPException(400, "Send an image file or an image url")
    image = _open_image(file.file.read(MAX_BYTES + 1) if file else _fetch(url))
    return {"results": _results(index.search(encoder.embed_image(image, **MODEL), k, collection=COLLECTION))}


@app.get("/similar/{point_id}")
def similar(point_id: uuid.UUID, k: int = Query(12, ge=1, le=50)):
    """Products that look like this one."""
    return {"results": _results(index.search(str(point_id), k, collection=COLLECTION))}


@app.post("/ingest")
def ingest(
    files: list[UploadFile] = File(...),
    name: str = Form("", max_length=200),
    product_type: str = Form("", max_length=60),
    x_ingest_token: str = Header(""),
):
    """Add user photos to the index. The same photo always gets the same id, so uploading it twice changes nothing."""
    token = os.getenv("INGEST_TOKEN")
    if not token:
        raise HTTPException(503, "Uploads are turned off on this server")
    if not secrets.compare_digest(x_ingest_token.encode(), token.encode()):
        raise HTTPException(401, "Missing or wrong upload key")
    if len(files) > MAX_FILES:
        raise HTTPException(413, f"At most {MAX_FILES} files per request")
    images = [(upload, data, _open_image(data)) for upload in files for data in [upload.file.read(MAX_BYTES + 1)]]
    ingested = []
    for upload, data, image in images:
        digest = hashlib.sha256(data).hexdigest()
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"user-upload:{digest}"))
        payload = {
            "item_id": f"user-{digest[:16]}",
            "name": name or Path(upload.filename or "upload").stem[:200],
            "image_url": _save_upload(data, f"{digest[:32]}.{image.format.lower()}"),
            "source": "user",
        } | ({"product_type": product_type} if product_type else {})
        index.upsert(point_id, encoder.embed_image(image, **MODEL), payload, collection=COLLECTION)
        ingested.append({"id": point_id, **payload})
    return {"ingested": ingested}


# ---------------------------------------------------------------------------------------------------------------
# Files: uploaded photos, then the website itself (mounted last so the API routes above take precedence).

app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR, check_dir=False), name="uploads")
if SITE_DIR.is_dir():
    app.mount("/", StaticFiles(directory=SITE_DIR, html=True), name="site")


def main():
    """`uv run semantic-image`: start the website and API on http://localhost:8000."""
    import uvicorn

    print("Starting on http://localhost:8000 (loading the model takes about a minute)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
