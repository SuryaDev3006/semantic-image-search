# Semantic Image Search

Find products by what they look like, in any language. Type in English, हिंदी, తెలుగు, Hinglish or Tenglish, paste a photo, or give an image link. The system searches 44,932 product photos from the Amazon Berkeley Objects catalog.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and a `.env` file in the project folder (see *Settings* below). Then run:

```bash
uv run semantic-image
```

Open http://localhost:8000. The first run installs everything and downloads the model, which takes a few minutes. After that it starts in about a minute. The site has three pages: Search, How it works, and Paper.

## How it works

1. **Understand the query.** One AI call (Gemini) turns the search into a short English description and spots the product type and color. For example, `नीले रंग का सोफा` becomes *blue sofa*, with Sofa and Blue detected.
2. **Search by look.** A multilingual CLIP model turns the description into a vector. Qdrant finds the 100 product photos with the closest vectors.
3. **Re-rank gently.** Products that match the detected type or color move up a little. Nothing is filtered out, so a wrong guess can't hide the right product.

Photo and image-link searches skip step 1. On a test of 1,000 searches in five languages, the right product is in the top 10 for **57%** of searches. The starting system managed 18%, and it found nothing for Hindi or Telugu script. The *How it works* page and the paper have the details.

## Settings

Create a `.env` file in the project folder. It is never committed.

| Setting | Needed | What it is for |
|---|---|---|
| `QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API_KEY` | yes | the Qdrant Cloud database holding the product vectors |
| `GEMINI_API_KEY_1`, `GEMINI_API_KEY_2`, … | recommended | the AI step; several keys are used in turn when one hits its limit. Without any key, searches run as typed |
| `INGEST_TOKEN` | no | turns on "Add your own photos"; this is the upload key users type |
| `SEARCH_ENCODER` | no | `mclip` (default, best) or `clip` |
| `GROQ_API_KEY_1`, … | research only | writes the test searches |

Run the tests with `uv run pytest`. To run in Docker instead: `docker build -t semantic-image . && docker run --env-file .env -p 7860:7860 semantic-image`, then open http://localhost:7860.

## Replacing the paper

The website shows whatever PDF is at **`site/paper.pdf`**. To use the final paper, save it as `site/paper.pdf`, replacing the old one, and keep the exact file name. Nothing else needs to change. The LaTeX draft in `paper/` is separate, and building it never overwrites `site/paper.pdf`.

## API

| Endpoint | What it does |
|---|---|
| `GET /search?q=…` | text search in any language. Options: `k`, `rewrite`, `filters=boost\|soft\|hard\|off`, and filters such as `color=` |
| `POST /search/image` | photo search (`file` or `url`) |
| `GET /similar/{id}` | products that look like this one |
| `POST /ingest` | add your own photos (needs the upload key in `X-Ingest-Token`) |
| `GET /health` | server status, and whether uploads are on |

## Research

The evaluation compares 8 versions of the system on 1,000 searches: 200 products, each searched in five ways of typing.

```bash
uv run python research/build_queries.py --n 200   # write the test searches -> research/data/queries.csv
uv run python research/reindex.py                 # embed every photo with multilingual CLIP (about 1.5 h on a CPU)
uv run python research/run_eval.py --tune         # choose the boost weight on the 40 design products
uv run python research/run_eval.py --split test   # measure on the 160 test products -> research/results/, site/metrics.json
uv run python paper/make_assets.py                # rebuild the paper's tables and figures from the results
```

AI outputs are cached in `research/cache/`, so re-running the evaluation is free and gives the same numbers. The LaTeX draft builds with `tectonic -X compile paper/main.tex`. It is XeLaTeX, and the Hindi and Telugu examples use the Nirmala UI font from Windows.

## Project layout

```
site/                   the website
  index.html            search page
  how-it-works.html     how the system works and how well it does
  paper.pdf             the paper shown on the website (replace this file to update it)
  metrics.json          results used by the How it works page
src/semantic_image/     the search server
  app.py                API endpoints; also serves the website
  rewrite.py            the AI step: query to English caption + detected type and color
  encoder.py            CLIP models that turn photos and text into vectors
  index.py              Qdrant search, filter boost and re-ranking
  llm.py                calls the AI, switching API keys when one is rate-limited
research/               test searches, evaluation scripts, cached AI outputs, results
  trials.ipynb          the original prototype notebook
paper/                  LaTeX draft of the paper and the script that builds its tables and figures
tests/                  automated tests
```
