"""Tests for Vercel entrypoint (api/index.py), vercel.json, requirements.txt, and static UI."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.index import app as vercel_app

REPO_ROOT = Path(__file__).resolve().parents[1]
HQ_HEADERS = {"X-Role": "HQ_COMMANDER", "X-Role-Secret": "dev-secret"}
RESPONDER_HEADERS = {"X-Role": "FIELD_RESPONDER", "X-Role-Secret": "dev-secret"}


def test_requirements_excludes_streamlit_and_folium() -> None:
    reqs = [
        line.strip().lower()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for banned in ("streamlit", "folium", "streamlit-folium", "pandas", "numpy"):
        assert banned not in reqs
    assert set(reqs) == {"fastapi", "pydantic", "python-dotenv", "google-genai", "networkx"}


def test_vercel_json_and_public_index_html() -> None:
    cfg = json.loads((REPO_ROOT / "vercel.json").read_text(encoding="utf-8"))
    rewrites = cfg.get("rewrites", [])
    assert {"source": "/api/(.*)", "destination": "/api/index.py"} in rewrites
    assert {"source": "/", "destination": "/public/index.html"} in rewrites

    html = (REPO_ROOT / "public" / "index.html").read_text(encoding="utf-8")
    assert "leaflet.js" in html
    assert "leaflet.css" in html
    assert "/api${path}" in html or "/api/" in html
    assert "navigator.geolocation" in html
    assert "HIGH" in html and "MED" in html and "SAFE" in html


def test_vercel_api_entrypoint_routes_under_api_prefix() -> None:
    client = TestClient(vercel_app)

    assert client.get("/api").status_code == 200
    assert client.get("/api/health").json() == {"status": "ok"}

    state_res = client.get("/api/state", headers=HQ_HEADERS)
    assert state_res.status_code == 200
    assert "nodes" in state_res.json()

    cycle_res = client.post("/api/dispatch/cycle", headers=HQ_HEADERS)
    assert cycle_res.status_code == 200

    sim_res = client.post("/api/simulate/flash_flood", headers=HQ_HEADERS)
    assert sim_res.status_code == 200

    rep_res = client.post(
        "/api/reports/field",
        headers=RESPONDER_HEADERS,
        json={"reporter_id": "v-unit", "status": "Safe", "segment_id": "seg-whc-hubn"},
    )
    assert rep_res.status_code == 200

    assist_res = client.post(
        "/api/assistant/command",
        headers=HQ_HEADERS,
        json={"command": "What is the status?"},
    )
    assert assist_res.status_code == 200
