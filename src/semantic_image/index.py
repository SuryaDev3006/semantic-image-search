"""The vector index: searching and adding products in Qdrant Cloud.

Two collections hold the same 44,932 products: one embedded with OpenAI CLIP, one with multilingual CLIP.
"""
import os
from functools import cache

from qdrant_client import QdrantClient, models

COLLECTION = os.getenv("QDRANT_COLLECTION", "functional-jade-anteater-amazon")  # OpenAI CLIP vectors
MCLIP_COLLECTION = os.getenv("QDRANT_MCLIP_COLLECTION", "abo-mclip-xlmr-b32")  # same points, multilingual CLIP vectors
# Metadata fields the LLM may detect. Order matters for soft search: the last field is relaxed first.
FILTER_FIELDS = ("product_type", "country", "color", "brand")

# Filter boost (the final design): re-rank the 100 nearest products, +0.02 per detected field they match.
# 0.02 maximised MRR@10 on the development split for both encoders (research/run_eval.py --tune).
BOOST_POOL = 100
BOOST_WEIGHT = float(os.getenv("BOOST_WEIGHT", "0.02"))


@cache
def client():
    return QdrantClient(url=os.environ["QDRANT_CLUSTER_ENDPOINT"], api_key=os.environ["QDRANT_API_KEY"])


def _query(query, k, filters, exclude_id=None, collection=COLLECTION):
    """Nearest neighbours of `query` (a vector or a point id) that match every filter."""
    must = [models.FieldCondition(key=key, match=models.MatchValue(value=value)) for key, value in filters.items()]
    must_not = [models.HasIdCondition(has_id=[exclude_id])] if exclude_id else []
    query_filter = models.Filter(must=must, must_not=must_not) if must or must_not else None
    return client().query_points(collection, query=query, query_filter=query_filter, limit=k, with_payload=True).points


def search(query, k=10, filters=None, soft=True, required=None, collection=COLLECTION):
    """query: a vector, or a point id for "more like this" (the point itself is excluded).

    `required` filters (chosen by the user) always apply. `filters` (inferred by the LLM) are
    all applied in hard mode; soft mode keeps those hits on top and, while short of k, drops
    inferred filters one at a time (FILTER_FIELDS order, last first) to fill the rest.
    """
    filters = {key: filters[key] for key in FILTER_FIELDS if filters and filters.get(key)}
    required = {key: value for key, value in (required or {}).items() if value}
    exclude_id = query if isinstance(query, str) else None
    hits = _query(query, k, filters | required, exclude_id, collection)
    while soft and len(hits) < k and filters:
        filters.popitem()
        seen = {hit.id for hit in hits}
        more = _query(query, k, filters | required, exclude_id, collection)
        hits += [hit for hit in more if hit.id not in seen][: k - len(hits)]
    return hits



def search_boosted(query, k=10, filters=None, required=None, weight=BOOST_WEIGHT, pool=BOOST_POOL, collection=COLLECTION):
    """Re-rank CLIP's top `pool` by score + weight per inferred filter the item matches.

    Unlike pre-filtering, a wrong filter guess (ABO's 524 product types overlap: SANDAL vs SHOES)
    can only demote the target, never drop it.
    """
    filters = {key: value for key, value in (filters or {}).items() if value}
    required = {key: value for key, value in (required or {}).items() if value}
    hits = _query(query, pool, required, query if isinstance(query, str) else None, collection)
    for hit in hits:
        hit.score += weight * sum(hit.payload.get(key) == value for key, value in filters.items())
    return sorted(hits, key=lambda hit: -hit.score)[:k]


@cache
def vocab(limit=80):
    """Most common values per filter field, so the LLM can only pick values that exist."""
    return {key: [hit.value for hit in client().facet(COLLECTION, key=key, limit=limit).hits] for key in FILTER_FIELDS}


def upsert(point_id, vector, payload, collection=COLLECTION):
    """Add or replace one product."""
    client().upsert(collection, points=[models.PointStruct(id=point_id, vector=vector, payload=payload)])


def ensure_indexes(collection=COLLECTION):
    """Keyword indexes for every filterable field (uploads carry source="user"). Idempotent."""
    for field in (*FILTER_FIELDS, "source"):
        client().create_payload_index(collection, field, models.PayloadSchemaType.KEYWORD)
