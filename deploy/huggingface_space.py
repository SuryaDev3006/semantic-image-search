"""Deploy the search API to a free Hugging Face Space, so the GitHub Pages website can use it.

    uv run python deploy/huggingface_space.py

Needs HF_TOKEN with write access in .env. The Space builds the Dockerfile and serves the API at
https://<hf-user>-semantic-image-search.hf.space (site/config.js points the website there).
Only the settings the server needs are copied from .env, and they are stored as private Space secrets.
"""
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
SPACE_NAME = "semantic-image-search"
WEBSITE = "https://suryadev3006.github.io"  # the GitHub Pages site allowed to call the API
SECRETS = ("QDRANT_", "GEMINI_API_KEY")  # .env keys whose names start with these become Space secrets

SPACE_CARD = """---
title: Semantic Image Search
emoji: 🔎
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

Search API for multilingual product image search (English, Hindi, Telugu, Hinglish, Tenglish).
Website: https://suryadev3006.github.io/semantic-image-search/
Code: https://github.com/SuryaDev3006/semantic-image-search
"""


def main():
    env = dotenv_values(ROOT / ".env")
    api = HfApi(token=env["HF_TOKEN"])
    space = f"{api.whoami()['name']}/{SPACE_NAME}"
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)

    for name, value in env.items():
        if name.startswith(SECRETS) and value:
            api.add_space_secret(space, name, value)
    api.add_space_variable(space, "ALLOWED_ORIGINS", WEBSITE)

    api.upload_folder(
        repo_id=space,
        repo_type="space",
        folder_path=ROOT,
        allow_patterns=["Dockerfile", "pyproject.toml", "uv.lock", "src/**", "site/**"],
        ignore_patterns=["**/__pycache__/**"],
        commit_message="Deploy search API",
    )
    api.upload_file(path_or_fileobj=SPACE_CARD.encode(), path_in_repo="README.md", repo_id=space, repo_type="space", commit_message="Space card")
    print(f"Deployed. Build log: https://huggingface.co/spaces/{space}  API: https://{space.replace('/', '-')}.hf.space/health")


if __name__ == "__main__":
    main()
