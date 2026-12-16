# Semantic Image Search

Find products by what they look like, in any language. Type in English, हिंदी, తెలుగు, Hinglish or Tenglish, paste a photo, or give an image link. The system searches 44,932 product photos from the Amazon Berkeley Objects catalog.

**Website:** https://suryadev3006.github.io/semantic-image-search/. It has three pages: Search, How it works, and Paper.

## How it works

1. **Understand the query.** One AI call (Gemini) turns the search into a short English description and spots the product type and color. For example, `नीले रंग का सोफा` becomes *blue sofa*, with Sofa and Blue detected.
2. **Search by look.** A multilingual CLIP model turns the description into a vector. Qdrant finds the 100 product photos with the closest vectors.
3. **Re-rank gently.** Products that match the detected type or color move up a little. Nothing is filtered out, so a wrong guess can't hide the right product.

Photo and image-link searches skip step 1. On a test of 1,000 searches in five languages, the right product is in the top 10 for **57%** of searches. The starting system managed 18%, and it found nothing for Hindi or Telugu script. The *How it works* page and the paper have the details.

## Run it locally

```bash
uv sync
uv run uvicorn semantic_image.app:app     # open http://localhost:8000
uv run pytest
```

Create a `.env` file in the project folder. It is never committed.

| Setting | Needed | What it is for |
|---|---|---|
| `QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API_KEY` | yes | the Qdrant Cloud database holding the product vectors |
| `GEMINI_API_KEY_1`, `GEMINI_API_KEY_2`, … | recommended | the AI step; several keys are used in turn when one hits its limit. Without any key, searches run as typed |
| `INGEST_TOKEN` | no | turns on "Add your own photos"; this is the upload key users type |
| `SEARCH_ENCODER` | no | `mclip` (default, best) or `clip` |
| `GROQ_API_KEY_1`, … | research only | writes the test searches |

## Replacing the paper

The website shows whatever PDF is at **`site/paper.pdf`**. To publish the final paper:

1. Save the final PDF as `site/paper.pdf`, replacing the old one. Keep the exact file name.
2. Commit and push to `main`.

GitHub Pages updates the site automatically, usually within a minute. Nothing else needs to change. The LaTeX draft in `paper/` is separate, and building it never overwrites `site/paper.pdf`.

## Hosting

- **Website:** GitHub Pages publishes the `site/` folder on every push to `main` (`.github/workflows/pages.yml`). One-time setup: on GitHub, open the repository's *Settings → Pages* and set *Source* to *GitHub Actions*. The How it works page and the paper always work there.
- **Live search for a demo:** run `uv run python deploy/start_demo.py` on a computer that has the `.env` file. It starts the search server, opens a free Cloudflare tunnel to it, and writes the tunnel's address into `site/config.js` and pushes it. About a minute later, search works on the website, for as long as the script keeps running. You need `cloudflared` once (`winget install Cloudflare.cloudflared`). No Cloudflare account is needed.
- **Running it permanently:** the `Dockerfile` packages the server (port 7860). Run it on any host with at least 2 GB of RAM, then set `SERVER` in `site/config.js` to its address and `ALLOWED_ORIGINS` on the server to the website's address.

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
site/                   the website (GitHub Pages)
  index.html            search page
  how-it-works.html     how the system works and how well it does
  paper.pdf             the paper shown on the website (replace this file to update it)
  metrics.json          results used by the How it works page
  config.js             where the search server is (filled in by deploy/start_demo.py)
src/semantic_image/     the search server
  app.py                API endpoints, and serves site/ when run locally
  rewrite.py            the AI step: query to English caption + detected type and color
  encoder.py            CLIP models that turn photos and text into vectors
  index.py              Qdrant search, filter boost and re-ranking
  llm.py                calls the AI, switching API keys when one is rate-limited
research/               test searches, evaluation scripts, cached AI outputs, results
  trials.ipynb          the original prototype notebook
paper/                  LaTeX draft of the paper and the script that builds its tables and figures
deploy/                 start_demo.py: run a live demo from this computer through a free tunnel
tests/                  automated tests
```
