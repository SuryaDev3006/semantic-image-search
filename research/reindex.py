"""Baseline B1: re-embed every catalog image with multilingual CLIP into a second Qdrant collection.

    uv run python research/reindex.py [--limit N]

Same point ids and payloads as the main collection. Resumable: points already there are skipped.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import requests
from PIL import Image
from qdrant_client import models

from semantic_image import encoder, index
from shared import MCLIP, MCLIP_COLLECTION, catalog, scroll_all


def fetch(url):
    try:
        return Image.open(BytesIO(requests.get(url, timeout=30).content)).convert("RGB")
    except Exception as error:
        print(f"  skip {url}: {type(error).__name__}", flush=True)
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()

    client = index.client()
    if not client.collection_exists(MCLIP_COLLECTION):
        size = len(encoder.embed_text("probe", **MCLIP))
        client.create_collection(MCLIP_COLLECTION, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE))
    existing = {str(p.id) for p in scroll_all(MCLIP_COLLECTION, payload=False)}
    todo = [p for p in catalog()[: args.limit] if str(p.id) not in existing]
    print(f"{len(existing)} already embedded, {len(todo)} to go", flush=True)

    started = time.monotonic()
    batches = [todo[start : start + args.batch] for start in range(0, len(todo), args.batch)]
    with ThreadPoolExecutor(args.workers) as pool:
        submit = lambda chunk: [pool.submit(fetch, p.payload["image_url"]) for p in chunk]  # noqa: E731
        pending = submit(batches[0]) if batches else []
        for number, chunk in enumerate(batches):
            images = [future.result() for future in pending]
            pending = submit(batches[number + 1]) if number + 1 < len(batches) else []  # download next while embedding
            pairs = [(p, image) for p, image in zip(chunk, images) if image]
            vectors = encoder.embed_images([image for _, image in pairs], **MCLIP)
            client.upsert(MCLIP_COLLECTION, points=[models.PointStruct(id=p.id, vector=v, payload=p.payload) for (p, _), v in zip(pairs, vectors)])
            done = sum(map(len, batches[: number + 1]))
            rate = done / (time.monotonic() - started)
            print(f"  {done}/{len(todo)}  {rate:.1f} img/s  eta {(len(todo) - done) / rate / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
