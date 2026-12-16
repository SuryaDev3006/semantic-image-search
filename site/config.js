// Where the search API lives.
// Locally (uv run uvicorn semantic_image.app:app) the API and the website share one server, so this is empty.
// On GitHub Pages the website is static, so it calls the API hosted on Hugging Face Spaces.
window.SEARCH_API = location.hostname.endsWith("github.io") ? "https://suryadev3006-semantic-image-search.hf.space" : "";
