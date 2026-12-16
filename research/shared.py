"""Constants and helpers shared by the research scripts (run them from the repo root with `uv run python research/<script>.py`)."""
import csv
import time
from pathlib import Path

from semantic_image import encoder, index

ROOT = Path(__file__).parent
QUERIES = ROOT / "data" / "queries.csv"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
SITE_METRICS = ROOT.parent / "site" / "metrics.json"  # read by the "How it works" page

SEED = 13
LANGS = ("en", "hi", "te", "hinglish", "tenglish")
# Writes the benchmark queries: a different vendor and model family from the Gemini rewriter, to avoid shared-model bias.
GEN_PROVIDER, GEN_MODEL = "groq", "openai/gpt-oss-120b"
MCLIP = encoder.MCLIP
MCLIP_COLLECTION = index.MCLIP_COLLECTION
PAYLOAD = ["item_id", "name", "brand", "product_type", "color", "country", "image_url", "source"]


def scroll_all(collection, payload=PAYLOAD):
    """Every point in a collection, in id order (deterministic)."""
    points, offset = [], None
    while True:
        page, offset = index.client().scroll(collection, limit=1000, offset=offset, with_payload=payload)
        points += page
        if offset is None:
            return points


def catalog():
    """ABO products only (user uploads excluded), sorted by id."""
    return sorted((p for p in scroll_all(index.COLLECTION) if p.payload.get("source") != "user"), key=lambda p: str(p.id))


def retry(fn, tries=6):
    for attempt in range(tries):
        try:
            return fn()
        except Exception as error:
            if attempt == tries - 1:
                raise
            wait = 5 * 2**attempt
            print(f"  retry in {wait}s after {type(error).__name__}: {str(error)[:120]}", flush=True)
            time.sleep(wait)


_last_call = [0.0]


def paced(fn, rpm):
    """retry(fn), at most `rpm` calls a minute (free-tier LLM quotas)."""
    wait = _last_call[0] + 60 / rpm - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_call[0] = time.monotonic()
    return retry(fn)


def read_queries():
    if not QUERIES.exists():
        return []
    with open(QUERIES, encoding="utf-8-sig", newline="") as file:  # utf-8-sig: Excel-friendly
        return list(csv.DictReader(file))
