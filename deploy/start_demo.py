"""Run the search server on this computer and connect it to the GitHub Pages website, for a live demo.

    uv run python deploy/start_demo.py

1. Starts the search server on this computer (http://localhost:8000).
2. Opens a free Cloudflare quick tunnel to it, which gives it a public https address.
   Needs cloudflared (once: winget install Cloudflare.cloudflared). No account needed.
3. Writes that address into site/config.js and pushes it. GitHub Pages picks it up about a minute later.

Search on the website works while this keeps running. Press Ctrl+C to stop.
"""
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "site" / "config.js"
TUNNEL_LOG = ROOT / "data" / "tunnel.log"
WEBSITE = "https://suryadev3006.github.io"  # the website allowed to call this server
PORT = 8000


def find_cloudflared():
    candidates = [shutil.which("cloudflared"), r"C:\Program Files (x86)\cloudflared\cloudflared.exe", r"C:\Program Files\cloudflared\cloudflared.exe"]
    return next((path for path in candidates if path and Path(path).exists()), None)


def wait_for(check, what, timeout=300):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(1)
    sys.exit(f"Gave up waiting for {what}.")


def server_ready():
    try:
        return requests.get(f"http://localhost:{PORT}/health", timeout=2).ok
    except requests.RequestException:
        return False


def tunnel_address():
    match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", TUNNEL_LOG.read_text(errors="ignore")) if TUNNEL_LOG.exists() else None
    return match and match.group(0)


def publish(address):
    """Point the website at `address` and push, so GitHub Pages redeploys with it."""
    config = CONFIG.read_text(encoding="utf-8")
    CONFIG.write_text(re.sub(r'const SERVER = ".*";', f'const SERVER = "{address}";', config), encoding="utf-8")
    subprocess.run(["git", "add", str(CONFIG)], cwd=ROOT, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Point the website at the demo server"], cwd=ROOT, check=True)
    subprocess.run(["git", "push", "-q"], cwd=ROOT, check=True)


def main():
    cloudflared = find_cloudflared() or sys.exit("cloudflared is not installed: winget install Cloudflare.cloudflared")
    TUNNEL_LOG.parent.mkdir(exist_ok=True)
    TUNNEL_LOG.unlink(missing_ok=True)

    print("Starting the search server (loading the model takes about a minute)...", flush=True)
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "semantic_image.app:app", "--port", str(PORT)], cwd=ROOT, env={**os.environ, "ALLOWED_ORIGINS": WEBSITE})
    with open(TUNNEL_LOG, "w") as log:
        tunnel = subprocess.Popen([cloudflared, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{PORT}"], stdout=log, stderr=log)
    try:
        wait_for(server_ready, "the search server")
        address = wait_for(tunnel_address, "the tunnel address")
        publish(address)
        print(f"\nLive. The search server is at {address}")
        print(f"Website: {WEBSITE}/semantic-image-search/ (search works there about a minute from now)")
        print("Keep this window open during the demo. Press Ctrl+C to stop.", flush=True)
        server.wait()
    except KeyboardInterrupt:
        pass
    finally:
        tunnel.terminate()
        server.terminate()


if __name__ == "__main__":
    main()
