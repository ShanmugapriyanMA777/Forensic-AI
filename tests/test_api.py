"""API Integration Tests for AIML-FIS FastAPI Backend."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app


def _make_png_bytes(w: int = 160, h: int = 120) -> bytes:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = 40
    arr[:, :, 1] = 80
    arr[20:80, 30:100, :] = [220, 120, 60]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_metadata_endpoints():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] in ("ok", "degraded")
        assert "device" in body

        r_ds = client.get("/api/datasets/info")
        assert r_ds.status_code == 200
        assert len(r_ds.json()["catalog"]) >= 8

        r_m = client.get("/api/model/metrics")
        assert r_m.status_code == 200
        assert "available" in r_m.json()


def test_auth_register_login_me():
    with TestClient(app) as client:
        email = "pytest_user@aiml-fis.local"
        # Try login first in case db persisted
        r_login = client.post("/api/auth/login", json={"email": email, "password": "secret-password-99"})
        if r_login.status_code != 200:
            r_reg = client.post(
                "/api/auth/register",
                json={"email": email, "full_name": "PyTest Analyst", "password": "secret-password-99"},
            )
            assert r_reg.status_code == 200
            token = r_reg.json()["access_token"]
        else:
            token = r_login.json()["access_token"]

        r_me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert r_me.status_code == 200
        assert r_me.json()["email"] == email

        r_unauth = client.get("/api/auth/me")
        assert r_unauth.status_code == 401


def test_upload_validation_rejects_bad_files():
    with TestClient(app) as client:
        r_ext = client.post("/api/analyze", files={"file": ("evil.exe", b"MZ1234", "application/octet-stream")})
        assert r_ext.status_code == 400

        r_corrupt = client.post("/api/analyze", files={"file": ("fake.png", b"not-an-image", "image/png")})
        assert r_corrupt.status_code == 400


def test_full_analyze_mask_report_delete_if_checkpoint_exists():
    ckpt = Path("checkpoints/aimlfis_hybrid_best.pt")
    if not ckpt.exists():
        # Skip live inference assertion only before training completes
        return
    with TestClient(app) as client:
        img_bytes = _make_png_bytes()
        r = client.post(
            "/api/analyze",
            files={"file": ("test_probe.png", img_bytes, "image/png")},
            data={"use_tta": "false"},
        )
        assert r.status_code == 200, r.text
        data = r.json()
        aid = data["id"]
        assert data["prediction"]["authenticity_label"] in {"authentic", "manipulated", "uncertain"}
        assert "mask" in data["layers"] and "gradcam" in data["layers"] and "prob" in data["layers"]

        # Mask endpoint
        rm = client.get(f"/api/analysis/{aid}/mask?layer=overlay")
        assert rm.status_code == 200 and rm.headers["content-type"] == "image/png"

        # PDF report endpoint
        rp = client.get(f"/api/analysis/{aid}/report")
        assert rp.status_code == 200 and rp.headers["content-type"] == "application/pdf"
        assert rp.content[:4] == b"%PDF"

        # History endpoint includes record
        rh = client.get("/api/analyses")
        assert rh.status_code == 200
        assert any(it["id"] == aid for it in rh.json()["items"])

        # Cleanup
        rd = client.delete(f"/api/analysis/{aid}")
        assert rd.status_code == 200 and rd.json()["deleted"] is True
