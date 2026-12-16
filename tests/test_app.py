"""Smoke tests: no model download, no Qdrant, no LLM (all monkeypatched)."""
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from semantic_image import app as app_module
from semantic_image import index

HIT = SimpleNamespace(id="11111111-1111-1111-1111-111111111111", score=0.9, payload={"name": "Blue sofa", "image_url": "x.jpg"})


@pytest.fixture
def fake(monkeypatch):
    calls = {}
    monkeypatch.setattr(app_module.encoder, "embed_text", lambda text, **model: [0.0] * 512)
    monkeypatch.setattr(app_module.encoder, "embed_image", lambda image, **model: [0.0] * 512)
    monkeypatch.setattr(app_module.index, "vocab", lambda: {"color": ["Blue"]})
    monkeypatch.setattr(app_module, "rewrite", lambda q, vocab: ("blue sofa", {"color": "Blue"}))
    monkeypatch.setattr(app_module.index, "search", lambda *args, **kwargs: calls.update(search=(args, kwargs)) or [HIT])
    monkeypatch.setattr(app_module.index, "search_boosted", lambda *args, **kwargs: calls.update(boosted=(args, kwargs)) or [HIT])
    monkeypatch.setattr(app_module.index, "upsert", lambda *args, **kwargs: calls.setdefault("upserts", []).append(args))
    monkeypatch.setattr(app_module, "_save_upload", lambda data, name: f"/uploads/{name}")
    monkeypatch.setenv("INGEST_TOKEN", "secret")
    return TestClient(app_module.app), calls  # no `with`: lifespan (model + Qdrant) doesn't run


def png():
    buffer = BytesIO()
    Image.new("RGB", (8, 8), "blue").save(buffer, "PNG")
    return buffer.getvalue()


def test_search_applies_inferred_and_explicit_filters(fake):
    client, calls = fake
    body = client.get("/search", params={"q": "नीला सोफा", "country": "IN", "filters": "hard"}).json()
    assert body["caption"] == "blue sofa" and body["filters"] == {"color": "Blue"}
    assert body["results"][0]["name"] == "Blue sofa"
    _, kwargs = calls["search"]
    assert kwargs["filters"] == {"color": "Blue"} and kwargs["required"]["country"] == "IN" and kwargs["soft"] is False


def test_ingest_requires_token_and_real_images(fake):
    client, calls = fake
    file = {"files": ("a.png", png(), "image/png")}
    assert client.post("/ingest", files=file).status_code == 401
    assert client.post("/ingest", files={"files": ("a.png", b"not an image", "image/png")}, headers={"X-Ingest-Token": "secret"}).status_code == 415
    first = client.post("/ingest", files=file, headers={"X-Ingest-Token": "secret"}).json()["ingested"][0]
    second = client.post("/ingest", files=file, headers={"X-Ingest-Token": "secret"}).json()["ingested"][0]
    assert first["id"] == second["id"] and first["source"] == "user"  # same bytes -> same point: idempotent
    assert len(calls["upserts"]) == 2


def test_image_url_blocks_private_hosts(fake):
    client, _ = fake
    assert client.post("/search/image", data={"url": "http://169.254.169.254/latest/meta-data"}).status_code == 400


def test_soft_search_relaxes_inferred_filters_only(monkeypatch):
    seen = []

    def fake_query(query, k, filters, exclude_id, collection):
        seen.append(dict(filters))
        return [SimpleNamespace(id=f"{len(seen)}-{i}") for i in range(2 if filters.get("color") else k)]

    monkeypatch.setattr(index, "_query", fake_query)
    hits = index.search([0.0], k=5, filters={"color": "Blue", "product_type": "SOFA"}, required={"country": "IN"})
    assert len(hits) == 5
    assert seen == [
        {"product_type": "SOFA", "color": "Blue", "country": "IN"},
        {"product_type": "SOFA", "country": "IN"},  # color dropped first, country (required) kept
    ]


def test_search_defaults_to_boost(fake):
    client, calls = fake
    client.get("/search", params={"q": "blue sofa"})
    assert calls["boosted"][1]["filters"] == {"color": "Blue"}


def test_boost_reranks_without_dropping(monkeypatch):
    hits = [SimpleNamespace(id=i, score=s, payload=p) for i, s, p in [(1, 0.30, {"color": "Red"}), (2, 0.29, {"color": "Blue"}), (3, 0.20, {"color": "Blue"})]]
    monkeypatch.setattr(index, "_query", lambda *args: [SimpleNamespace(**vars(h)) for h in hits])
    ranked = index.search_boosted([0.0], k=3, filters={"color": "Blue"}, weight=0.02)
    assert [h.id for h in ranked] == [2, 1, 3]  # matching item promoted; non-matching one kept, not filtered out
