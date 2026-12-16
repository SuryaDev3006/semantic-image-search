"""Evaluate every version of the system on the benchmark and write the results for the paper and the website.

    uv run python research/run_eval.py --split test     # headline results
    uv run python research/run_eval.py --split dev      # the 40 products used for design decisions
    uv run python research/run_eval.py --tune           # boost-weight grid on the dev split

The first 40 products in queries.csv are the dev split; the other 160 are the test split.

Versions (each returns the top 10 of the same 44,932 products):
    B0  query as typed -> English CLIP                     (the starting point)
    B1  query as typed -> multilingual CLIP
    S1  LLM rewrite -> English CLIP
    S2  LLM rewrite + detected filters, hard pre-filter
    S3  LLM rewrite + detected filters, soft pre-filter (relaxed when too few match)
    S4  LLM rewrite + detected filters as a re-ranking boost
    S5  LLM rewrite -> multilingual CLIP
    S6  LLM rewrite + boost -> multilingual CLIP           (the final system)

Relevance: grade 2 = the target product or an identical listing (image cosine >= DUP_THRESHOLD and same
color; ABO lists one product per size). Grade 1 = same product type and color. Recall@k and MRR count
grade 2 only; nDCG@10 also counts grade 1, which favours the filter versions by construction.
LLM rewrites are cached in research/cache/, so re-runs are free and give the same numbers.
"""
import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import numpy as np

from semantic_image import encoder, index
from semantic_image.rewrite import MODEL as REWRITE_MODEL
from semantic_image.rewrite import rewrite_strict
from shared import CACHE, GEN_MODEL, LANGS, MCLIP, MCLIP_COLLECTION, RESULTS, SEED, SITE_METRICS, read_queries, retry

K = 10
DEV_TARGETS = 40
DUP_THRESHOLD = 0.98  # size variants share one photo (cosine 1.0); 0.95 let different products in
PROPOSED = "S6"
MCLIP_BOOST_WEIGHT = 0.02  # maximises dev MRR@10 (--tune), the same optimum as CLIP's index.BOOST_WEIGHT
TUNE_WEIGHTS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08)
BOOTSTRAP = 2000
LATENCY_SAMPLE = 30
METRICS = ("recall@10", "mrr@10", "recall@1", "recall@5", "ndcg@10")
SYSTEMS = {
    "B0": "Raw query → CLIP (English-only)",
    "B1": "Raw query → multilingual CLIP (XLM-R)",
    "S1": "LLM rewrite → CLIP",
    "S2": "LLM rewrite + filters (hard) → CLIP",
    "S3": "LLM rewrite + filters (soft) → CLIP",
    "S4": "LLM rewrite + filter boost → CLIP",
    "S5": "LLM rewrite → multilingual CLIP",
    "S6": "LLM rewrite + filter boost → multilingual CLIP",
}


# ---------------------------------------------------------------------------------------------------------------
# Relevance and scoring


def norm(color):
    return str(color).strip().lower() if color else None


def build_qrels(target_ids):
    """For each target: its identical listings (grade 2), plus the type and color that define grade 1. Cached."""
    path = CACHE / f"qrels-{DUP_THRESHOLD}.json"
    qrels = json.loads(path.read_text()) if path.exists() else {}
    missing = [t for t in target_ids if t not in qrels]
    client = index.client()
    for start in range(0, len(missing), 64):
        for p in client.retrieve(index.COLLECTION, missing[start : start + 64], with_payload=True, with_vectors=True):
            near = client.query_points(index.COLLECTION, query=p.vector, score_threshold=DUP_THRESHOLD, limit=200, with_payload=["color"]).points
            color = norm(p.payload.get("color"))
            qrels[str(p.id)] = {
                "dups": [str(n.id) for n in near if norm(n.payload.get("color")) == color] or [str(p.id)],
                "product_type": p.payload.get("product_type"),
                "color": color,
                "payload": {key: p.payload.get(key) for key in ("product_type", "color", "country", "brand", "image_url", "name")},
            }
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(qrels))
    return qrels


def grade(hit, rel):
    if str(hit.id) in rel["dups"]:
        return 2
    same_type = hit.payload.get("product_type") == rel["product_type"]
    return 1 if same_type and (rel["color"] is None or norm(hit.payload.get("color")) == rel["color"]) else 0


def score(grades, n_dups):
    first = next((rank for rank, g in enumerate(grades, 1) if g == 2), None)
    dcg = sum((2**g - 1) / np.log2(rank + 1) for rank, g in enumerate(grades, 1))
    ideal = [2] * min(n_dups, K) + [1] * (K - min(n_dups, K))  # assumes >= K same-type-and-color items exist
    idcg = sum((2**g - 1) / np.log2(rank + 1) for rank, g in enumerate(ideal, 1))
    return {
        "recall@1": float(first == 1),
        "recall@5": float(first is not None and first <= 5),
        "recall@10": float(first is not None),
        "mrr@10": 1 / first if first else 0.0,
        "ndcg@10": dcg / idcg,
    }


# ---------------------------------------------------------------------------------------------------------------
# Statistics


def resampled_means(values, groups, rng):
    """Cluster bootstrap: resample target products, since each product has one query per language."""
    unique, inverse = np.unique(np.asarray(groups), return_inverse=True)
    sums, counts = np.bincount(inverse, weights=np.asarray(values, dtype=float)), np.bincount(inverse)
    sample = rng.integers(0, len(unique), (BOOTSTRAP, len(unique)))
    return sums[sample].sum(axis=1) / counts[sample].sum(axis=1)


def bootstrap_ci(values, groups, rng):
    means = resampled_means(values, groups, rng)
    return [round(float(np.mean(values)), 4), round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def paired_test(a, b, groups, rng):
    """Mean difference a-b with a two-sided paired (cluster) bootstrap p-value."""
    diff = np.asarray(a) - np.asarray(b)
    means = resampled_means(diff, groups, rng)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"diff": round(float(diff.mean()), 4), "p": round(float(min(p, 1.0)), 4)}


def percentiles(values):
    return {"p50": round(float(np.percentile(values, 50)), 1), "p95": round(float(np.percentile(values, 95)), 1)} if values else None


# ---------------------------------------------------------------------------------------------------------------
# Steps


def load_queries(split, verified_only):
    queries = read_queries()
    dev = set(list(dict.fromkeys(q["target_id"] for q in queries))[:DEV_TARGETS])
    queries = [q for q in queries if (q["target_id"] in dev) == (split == "dev")]
    if verified_only:
        queries = [q for q in queries if q["verified"].strip().lower() in ("1", "y", "yes", "true")]
    if not queries:
        raise SystemExit("No queries: run research/build_queries.py first (and mark rows verified=1 for --verified-only).")
    return queries


def rewrites_for(texts, workers):
    """{query: {caption, filters}} from the cache; missing ones from the LLM in parallel. Failures fall back to the raw query."""
    path = CACHE / "rewrites.jsonl"
    cache = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("model") == REWRITE_MODEL:
                cache[row["query"]] = row
    vocab, failures = index.vocab(), 0
    todo = [t for t in dict.fromkeys(texts) if t not in cache]
    CACHE.mkdir(exist_ok=True)

    def one(text):
        try:
            return text, retry(lambda: rewrite_strict(text, vocab))
        except Exception as error:
            return text, error

    with open(path, "a", encoding="utf-8") as file, ThreadPoolExecutor(workers) as pool:
        for number, future in enumerate(as_completed([pool.submit(one, t) for t in todo]), 1):
            text, out = future.result()
            if isinstance(out, Exception):
                print(f"  rewrite failed for {text!r}: {out}", flush=True)
                failures += 1
                continue
            cache[text] = {"query": text, "model": REWRITE_MODEL, "caption": out[0], "filters": out[1]}
            file.write(json.dumps(cache[text], ensure_ascii=False) + "\n")
            file.flush()
            if number % 50 == 0:
                print(f"  rewrites {number}/{len(todo)}", flush=True)
    return {t: cache.get(t, {"query": t, "caption": t, "filters": {}}) for t in texts}, failures


def run_systems(texts, rewrites):
    """Run all 8 versions on every query. Returns {(query index, system): (hits, search ms)}."""
    captions = [rewrites[t]["caption"] for t in texts]
    vectors = {
        "clip_raw": encoder.embed_texts(texts),
        "clip_caption": encoder.embed_texts(captions),
        "mclip_raw": encoder.embed_texts(texts, **MCLIP),
        "mclip_caption": encoder.embed_texts(captions, **MCLIP),
    }

    def run(i, system):
        filters = rewrites[texts[i]]["filters"]
        started = time.perf_counter()
        hits = {
            "B0": lambda: index.search(vectors["clip_raw"][i], K),
            "B1": lambda: index.search(vectors["mclip_raw"][i], K, collection=MCLIP_COLLECTION),
            "S1": lambda: index.search(vectors["clip_caption"][i], K),
            "S2": lambda: index.search(vectors["clip_caption"][i], K, filters=filters, soft=False),
            "S3": lambda: index.search(vectors["clip_caption"][i], K, filters=filters, soft=True),
            "S4": lambda: index.search_boosted(vectors["clip_caption"][i], K, filters=filters, weight=index.BOOST_WEIGHT),
            "S5": lambda: index.search(vectors["mclip_caption"][i], K, collection=MCLIP_COLLECTION),
            "S6": lambda: index.search_boosted(vectors["mclip_caption"][i], K, filters=filters, weight=MCLIP_BOOST_WEIGHT, collection=MCLIP_COLLECTION),
        }[system]()
        return hits, (time.perf_counter() - started) * 1000

    jobs = [(i, s) for s in SYSTEMS for i in range(len(texts))]
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(jobs, pool.map(lambda job: run(*job), jobs)))


def score_runs(queries, qrels, outputs):
    per_query, search_ms = [], {s: [] for s in SYSTEMS}
    for (i, system), (hits, ms) in outputs.items():
        q, rel = queries[i], qrels[queries[i]["target_id"]]
        grades = [grade(hit, rel) for hit in hits] + [0] * (K - len(hits))
        per_query.append({"qid": q["qid"], "lang": q["lang"], "system": system, **score(grades, len(rel["dups"])), "top": [str(h.id) for h in hits]})
        search_ms[system].append(ms)
    return per_query, search_ms


def measure_latency(texts):
    """Single-query latency, timed one call at a time (cached or batched timings would mislead)."""
    embed_ms, rewrite_ms, vocab = {"clip": [], "mclip": []}, [], index.vocab()
    for text in texts[:LATENCY_SAMPLE]:
        started = time.perf_counter()
        try:
            rewrite_strict(text, vocab)
            rewrite_ms.append((time.perf_counter() - started) * 1000)
        except Exception:
            pass
        for name, model in [("clip", {}), ("mclip", MCLIP)]:
            started = time.perf_counter()
            encoder.embed_text(text, **model)
            embed_ms[name].append((time.perf_counter() - started) * 1000)
    return rewrite_ms, embed_ms


def statistics(per_query, langs):
    """Confidence intervals for every version, then paired tests of the final system against each other version.

    Both draw from one seeded generator, so the order of calls here is part of the result.
    """
    rng = np.random.default_rng(SEED)
    rows = lambda system, lang: [r for r in per_query if r["system"] == system and (lang == "all" or r["lang"] == lang)]  # noqa: E731
    target_of = lambda r: r["qid"].split("-")[0]  # noqa: E731
    results = {s: {lang: {m: bootstrap_ci([r[m] for r in rows(s, lang)], [target_of(r) for r in rows(s, lang)], rng) for m in METRICS} for lang in [*langs, "all"]} for s in SYSTEMS}

    def aligned(system, lang, metric):
        return [r[metric] for r in sorted(rows(system, lang), key=lambda r: r["qid"])]

    def groups(lang):
        return [target_of(r) for r in sorted(rows(PROPOSED, lang), key=lambda r: r["qid"])]

    significance = {
        lang: {f"{PROPOSED} vs {other}": {m: paired_test(aligned(PROPOSED, lang, m), aligned(other, lang, m), groups(lang), rng) for m in ("recall@10", "mrr@10")} for other in SYSTEMS if other != PROPOSED}
        for lang in [*langs, "all"]
    }
    return results, significance


def filter_quality(queries, qrels, rewrites, langs):
    """How often each field is detected, how often the detected value matches the catalog, and cross-language consistency."""
    stats = {}
    for lang in [*langs, "all"]:
        stats[lang] = {}
        for field in index.FILTER_FIELDS:
            picked = [(q, rewrites[q["query"]]["filters"][field]) for q in queries if (lang == "all" or q["lang"] == lang) and field in rewrites[q["query"]]["filters"]]
            correct = sum(value == qrels[q["target_id"]]["payload"].get(field) for q, value in picked)
            total = sum(1 for q in queries if lang == "all" or q["lang"] == lang)
            stats[lang][field] = {"extracted": len(picked), "rate": round(len(picked) / total, 4), "precision": round(correct / len(picked), 4) if picked else None}

    by_target = {}
    for q in queries:
        by_target.setdefault(q["target_id"], {})[q["lang"]] = rewrites[q["query"]]["filters"]
    consistency = {
        lang: round(float(np.mean([f[lang] == f["en"] for f in by_target.values() if lang in f and "en" in f])), 4)
        for lang in langs
        if lang != "en" and any(lang in f and "en" in f for f in by_target.values())
    }
    return stats, consistency, len(by_target)


def pick_examples(queries, qrels, rewrites, outputs, per_query, langs):
    """One example per language for the website: where the final system has the product in its top 4 and B1 does not."""
    ranked = {(r["qid"], r["system"]): r for r in per_query}
    index_of = {q["qid"]: i for i, q in enumerate(queries)}

    def top4(q, system):
        hits = {str(h.id): h for h in outputs[(index_of[q["qid"]], system)][0]}
        return [hits[i] for i in ranked[(q["qid"], system)]["top"][:4]]

    def found(q, system):
        return any(grade(hit, qrels[q["target_id"]]) == 2 for hit in top4(q, system))

    examples = []
    for lang in langs:
        pool = [q for q in queries if q["lang"] == lang]
        contrast = [q for q in pool if found(q, PROPOSED) and not found(q, "B1")]
        success = [q for q in pool if found(q, PROPOSED)]
        for q in (contrast or success or pool)[:1]:
            rel = qrels[q["target_id"]]
            examples.append({
                "lang": lang,
                "query": q["query"],
                "caption": rewrites[q["query"]]["caption"],
                "filters": rewrites[q["query"]]["filters"],
                "target": rel["payload"],
                "systems": {
                    system: [{"image_url": hit.payload.get("image_url"), "name": hit.payload.get("name"), "grade": grade(hit, rel)} for hit in top4(q, system)]
                    for system in ("B1", PROPOSED)
                },
            })
    return examples


def error_analysis(queries, qrels, rewrites, per_query):
    """Queries S1 finds that a filter version loses, and how many of those had a wrong detected filter value."""

    def wrong_filter(q):
        target = qrels[q["target_id"]]["payload"]
        return any(target.get(field) != value for field, value in rewrites[q["query"]]["filters"].items())

    hit = {(r["qid"], r["system"]): r["recall@10"] for r in per_query}
    analysis = {}
    for system in ("S2", "S3", "S4"):
        lost = [q for q in queries if hit[(q["qid"], "S1")] and not hit[(q["qid"], system)]]
        gained = [q for q in queries if hit[(q["qid"], system)] and not hit[(q["qid"], "S1")]]
        analysis[system] = {
            "lost_vs_S1": len(lost),
            "gained_vs_S1": len(gained),
            "lost_with_wrong_filter": round(float(np.mean([wrong_filter(q) for q in lost])), 4) if lost else None,
        }
    analysis["queries_with_wrong_filter"] = round(float(np.mean([wrong_filter(q) for q in queries])), 4)
    return analysis


def tune(queries, qrels, rewrites):
    """Boost-weight grid on the dev split, per encoder: fetch each query's 100 candidates once, re-rank per weight."""
    captions = [rewrites[q["query"]]["caption"] for q in queries]
    setups = {"clip": (encoder.embed_texts(captions), index.COLLECTION), "mclip": (encoder.embed_texts(captions, **MCLIP), MCLIP_COLLECTION)}
    out = {}
    for name, (vectors, collection) in setups.items():
        pools = list(ThreadPoolExecutor(8).map(lambda v: index._query(v, index.BOOST_POOL, {}, None, collection), vectors))
        print(f"\n{name}: {'weight':>8}{'recall@10':>11}{'mrr@10':>9}   (dev split, {len(queries)} queries)")
        grid = []
        for weight in TUNE_WEIGHTS:
            scores = []
            for q, pool in zip(queries, pools):
                filters, rel = rewrites[q["query"]]["filters"], qrels[q["target_id"]]
                boosted = sorted(pool, key=lambda h: -(h.score + weight * sum(h.payload.get(f) == v for f, v in filters.items())))[:K]
                scores.append(score([grade(h, rel) for h in boosted] + [0] * (K - len(boosted)), len(rel["dups"])))
            grid.append({"weight": weight, "recall@10": round(float(np.mean([s["recall@10"] for s in scores])), 4), "mrr@10": round(float(np.mean([s["mrr@10"] for s in scores])), 4)})
            print(f"{'':6}{weight:>8}{grid[-1]['recall@10']:>11.3f}{grid[-1]['mrr@10']:>9.3f}")
        out[name] = {"pool": index.BOOST_POOL, "grid": grid}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "tune.json").write_text(json.dumps({"n_queries": len(queries), **out}, indent=1))


def write_outputs(split, metrics, per_query):
    text = json.dumps(metrics, indent=1, ensure_ascii=False)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"metrics-{split}.json").write_text(text, encoding="utf-8")
    if split == "test":  # the website shows the headline (test) results only
        SITE_METRICS.write_text(text, encoding="utf-8")
    with open(RESULTS / f"per_query-{split}.csv", "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["qid", "lang", "system", *METRICS, "top"])
        writer.writeheader()
        writer.writerows({**r, "top": " ".join(r["top"])} for r in per_query)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--tune", action="store_true", help="grid-search the boost weight on the dev split, then exit")
    parser.add_argument("--verified-only", action="store_true", help="only rows marked verified=1 in queries.csv")
    parser.add_argument("--workers", type=int, default=8, help="parallel LLM rewrite calls")
    args = parser.parse_args()
    split = "dev" if args.tune else args.split

    queries = load_queries(split, args.verified_only)
    texts = [q["query"] for q in queries]
    print(f"{len(queries)} queries over {len({q['target_id'] for q in queries})} targets", flush=True)
    qrels = build_qrels(sorted({q["target_id"] for q in queries}))
    rewrites, failures = rewrites_for(texts, args.workers)
    if args.tune:
        return tune(queries, qrels, rewrites)

    outputs = run_systems(texts, rewrites)
    per_query, search_ms = score_runs(queries, qrels, outputs)
    rewrite_ms, embed_ms = measure_latency(texts)
    langs = [lang for lang in LANGS if any(q["lang"] == lang for q in queries)]
    results, significance = statistics(per_query, langs)
    filters, consistency, n_targets = filter_quality(queries, qrels, rewrites, langs)

    metrics = {
        "error_analysis": error_analysis(queries, qrels, rewrites, per_query),
        "generated": date.today().isoformat(),
        "verified_only": args.verified_only,
        "split": split,
        "proposed": PROPOSED,
        "boost": {"weight": index.BOOST_WEIGHT, "weight_mclip": MCLIP_BOOST_WEIGHT, "pool": index.BOOST_POOL},
        "n_queries": len(queries),
        "n_targets": n_targets,
        "corpus": index.client().count(index.COLLECTION).count,
        "k": K,
        "dup_threshold": DUP_THRESHOLD,
        "models": {"clip": f"{encoder.MODEL} ({encoder.PRETRAINED})", "mclip": f"{MCLIP['model']} ({MCLIP['pretrained']})", "rewriter": REWRITE_MODEL, "query_generator": GEN_MODEL},
        "systems": SYSTEMS,
        "langs": langs,
        "metrics": list(METRICS),
        "results": results,
        "significance": significance,
        "filters": filters,
        "filter_consistency_vs_en": consistency,
        "rewrite_failures": failures,
        "latency_ms": {
            "rewrite": percentiles(rewrite_ms),
            "embed_clip": percentiles(embed_ms["clip"]),
            "embed_mclip": percentiles(embed_ms["mclip"]),
            "search": {s: percentiles(v) for s, v in search_ms.items()},
        },
        "examples": pick_examples(queries, qrels, rewrites, outputs, per_query, langs),
    }
    write_outputs(split, metrics, per_query)

    for metric in ("recall@10", "mrr@10"):
        print(f"\n{'':4}" + "".join(f"{lang:>10}" for lang in [*langs, "all"]) + f"   ({metric}, {split} split)")
        for s in SYSTEMS:
            print(f"{s:4}" + "".join(f"{results[s][lang][metric][0]:>10.3f}" for lang in [*langs, "all"]))
    print(f"\nrewrite failures: {failures}; wrote {RESULTS / f'metrics-{split}.json'}")


if __name__ == "__main__":
    main()
