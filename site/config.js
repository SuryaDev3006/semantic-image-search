// Where the search server is.
// Locally (uv run uvicorn semantic_image.app:app) the server also serves this website, so no address is needed.
// On GitHub Pages the website is static: SERVER is the public address of a running search server.
// deploy/start_demo.py fills it in automatically.
const SERVER = "https://cheap-reception-table-chart.trycloudflare.com";
window.SEARCH_API = location.hostname.endsWith("github.io") ? SERVER : "";
