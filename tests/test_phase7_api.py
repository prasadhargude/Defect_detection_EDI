"""Phase 7 end-to-end FastAPI backend tests (upload -> inspect -> review -> report)."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from service.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def _make_png_bytes(with_hole: bool = True) -> bytes:
    img = Image.new("RGB", (256, 256), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    draw.rectangle([48, 48, 208, 208], fill=(210, 210, 210))
    if with_hole:
        draw.ellipse([108, 108, 148, 148], fill=(20, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def test_health_and_categories(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    cats = client.get("/api/categories")
    assert cats.status_code == 200
    names = [c["id"] for c in cats.json()]
    assert len(names) == 7
    assert "Casting_class1" in names
    assert "STEEL" in names


def test_models_registry_and_reload(client: TestClient) -> None:
    r = client.get("/api/models")
    assert r.status_code == 200
    body = r.json()
    assert body["total_slots"] > 0

    rel = client.post("/api/models/reload")
    assert rel.status_code == 200
    assert rel.json()["ok"] is True


def test_inspect_upload_review_and_reports_e2e(client: TestClient) -> None:
    img_bytes = _make_png_bytes()
    r = client.post(
        "/api/inspect",
        data={"category": "Casting_class1", "operator": "pytest", "batch_id": "T-01"},
        files={"file": ("part.png", img_bytes, "image/png")},
    )
    assert r.status_code == 200, r.text
    insp = r.json()
    assert insp["category"] == "Casting_class1"
    assert insp["verdict"] in {"NORMAL", "ANOMALOUS", "REVIEW"}
    assert "reason_codes" in insp
    assert insp["image_url"].startswith("/api/storage/")
    assert insp["overlay_url"].startswith("/api/storage/")

    # Fetch persisted record
    got = client.get(f"/api/inspections/{insp['id']}")
    assert got.status_code == 200
    assert got.json()["id"] == insp["id"]

    # Fetch stored image
    img_res = client.get(insp["image_url"])
    assert img_res.status_code == 200

    # Submit reviewer override and confirm original AI verdict is preserved
    rev = client.post(
        f"/api/review/{insp['id']}",
        json={"decision": "ANOMALOUS", "reason": "Pytest override check", "reviewer": "qa"},
    )
    assert rev.status_code == 200
    rev_body = rev.json()
    assert rev_body["original_ai_verdict"] == insp["ai_verdict"]
    assert rev_body["effective_verdict"] == "ANOMALOUS"

    # Reject unknown category cleanly
    bad = client.post(
        "/api/inspect",
        data={"category": "MPDD_fake"},
        files={"file": ("part.png", img_bytes, "image/png")},
    )
    assert bad.status_code == 400

    # Reports CSV & PDF export
    csv_r = client.get("/api/reports/export/csv")
    assert csv_r.status_code == 200
    assert insp["id"] in csv_r.text

    pdf_r = client.get("/api/reports/export/pdf")
    assert pdf_r.status_code == 200
    assert pdf_r.content.startswith(b"%PDF")
