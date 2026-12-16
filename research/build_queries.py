"""Build the benchmark: sample target products, have an LLM write one shopper query per target in 5 languages.

    uv run python research/build_queries.py --n 200

Writes research/data/queries.csv (qid, target_id, lang, query, verified). Re-runs only add missing targets,
and growing --n keeps earlier targets (seeded shuffle, prefix-stable). Hand-check rows in Excel and set
verified=1: headline numbers are reported on verified rows.
"""
import argparse
import csv
import json
import random

from semantic_image import llm
from shared import GEN_MODEL, GEN_PROVIDER, LANGS, QUERIES, SEED, catalog, paced, read_queries

PROMPT = """You write realistic e-commerce search queries for a multilingual image-retrieval benchmark.
For each product, write the query a shopper might type to find it in a photo catalog: 4-12 words describing
what it looks like (object, color, material, style). No brand, no model numbers, no sizes. Conversational is fine.
Then render that same query as:
- hi: Hindi, Devanagari script
- te: Telugu, Telugu script
- hinglish: Hindi-English code-mixed in Latin script, as typed in India (e.g. "mujhe blue sofa chahiye")
- tenglish: Telugu-English code-mixed in Latin script (e.g. "naaku blue sofa kaavali")
Keep the meaning identical across languages; keep English product words where people really type them.
Code-mixed queries must contain real Hindi/Telugu words (verbs, postpositions: chahiye, dikhao, wala, ke liye /
kaavali, chupinchu, unna, kosam) and must never equal the English query.
Return JSON: {"queries": [{"id": "...", "en": "...", "hi": "...", "te": "...", "hinglish": "...", "tenglish": "..."}]}

Products (JSON lines):
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="number of target products")
    parser.add_argument("--batch", type=int, default=10, help="products per LLM call")
    parser.add_argument("--rpm", type=float, default=10)
    args = parser.parse_args()

    products = [p for p in catalog() if p.payload.get("name")]
    random.Random(SEED).shuffle(products)
    done = {row["target_id"] for row in read_queries()}
    todo = [p for p in products[: args.n] if str(p.id) not in done]
    print(f"{len(done)} targets already built, {len(todo)} to go", flush=True)

    QUERIES.parent.mkdir(parents=True, exist_ok=True)
    if not QUERIES.exists():
        QUERIES.write_text("qid,target_id,lang,query,verified\n", encoding="utf-8-sig")
    for start in range(0, len(todo), args.batch):
        chunk = todo[start : start + args.batch]
        lines = "\n".join(
            json.dumps({"id": str(p.id), "name": p.payload["name"], "type": p.payload.get("product_type"), "color": p.payload.get("color")}, ensure_ascii=False)
            for p in chunk
        )
        call = lambda: json.loads(  # noqa: E731
            llm.chat(GEN_PROVIDER, model=GEN_MODEL, temperature=0.7, response_format={"type": "json_object"}, messages=[{"role": "user", "content": PROMPT + lines}], timeout=120)
            .choices[0]
            .message.content
        )["queries"]
        generated = {q.get("id"): q for q in paced(call, args.rpm)}
        with open(QUERIES, "a", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            for p in chunk:
                q = generated.get(str(p.id), {})
                if all(str(q.get(lang, "")).strip() for lang in LANGS):  # skip incomplete; a re-run retries them
                    writer.writerows([f"{str(p.id)[:8]}-{lang}", p.id, lang, q[lang].strip(), ""] for lang in LANGS)
        print(f"  {min(start + args.batch, len(todo))}/{len(todo)} targets", flush=True)


if __name__ == "__main__":
    main()
