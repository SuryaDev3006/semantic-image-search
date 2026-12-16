# The search API and website, packaged for Hugging Face Spaces (Docker SDK: port 7860, runs as user 1000).
# Build and run locally:  docker build -t semantic-image . && docker run --env-file .env -p 7860:7860 semantic-image
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/uv

RUN useradd --create-home --uid 1000 user && mkdir /app && chown user /app
USER user
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy HF_HOME=/app/.cache/huggingface PATH="/app/.venv/bin:$PATH"

# Dependencies first (cached layer), then the code and the website.
COPY --chown=user pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY --chown=user src ./src
COPY --chown=user site ./site
RUN uv sync --frozen --no-dev

# Download the multilingual CLIP weights at build time, so the server starts without downloading.
RUN python -c "from semantic_image import encoder; encoder.load(**encoder.MCLIP)"

EXPOSE 7860
CMD ["uvicorn", "semantic_image.app:app", "--host", "0.0.0.0", "--port", "7860"]
