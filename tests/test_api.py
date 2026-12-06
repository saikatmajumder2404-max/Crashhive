"""
Tests for FastAPI endpoints.
"""
import io
import os
import sys
import unittest
from unittest.mock import patch
from PIL import Image

os.environ["PRELOAD_MODELS"] = "false"

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from application import app


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 120, 120)).save(buf, format="PNG")
    return buf.getvalue()


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_check(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["version"], "2.0.0")
        self.assertIn("models_loaded", data)

    def test_verdicts_not_found(self):
        resp = self.client.get("/verdicts?output_dir=non_existent_dir_12345")
        self.assertEqual(resp.status_code, 404)

    def test_job_not_found(self):
        resp = self.client.get("/jobs/non_existent_job_123")
        self.assertEqual(resp.status_code, 404)

    def test_analyze_invalid_dir(self):
        resp = self.client.post("/analyze", json={
            "base_dir": "/non_existent_folder_abc",
            "vehicle": "truck",
            "max_images": 1,
        })
        self.assertEqual(resp.status_code, 400)

    def test_analyze_invalid_vehicle(self):
        resp = self.client.post("/analyze", json={
            "base_dir": "/tmp",
            "vehicle": "spaceship",
            "max_images": 1,
        })
        self.assertEqual(resp.status_code, 400)

    def test_upload_invalid_image(self):
        resp = self.client.post(
            "/analyze/upload",
            files={"files": ("bad.png", b"not-an-image", "image/png")},
            data={"vehicle": "truck"},
        )
        self.assertEqual(resp.status_code, 400)

    def test_upload_sync_mocked_pipeline(self):
        def fake_pipeline(ctx, persist_output=True):
            ctx.verdicts = {"front bumper": {"status": "DAMAGED", "type": "dented", "views": [1], "yolo_support": True}}
            ctx.records = [{"view": 1, "part": "front bumper", "final": "damage"}]
            return ctx

        with patch("API.analyzeController._run_pipeline_sync", side_effect=fake_pipeline):
            resp = self.client.post(
                "/analyze/upload",
                files={"files": ("front.png", _make_png_bytes(), "image/png")},
                data={"vehicle": "sedan", "sync": "true"},
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "completed")
        self.assertEqual(data["image_count"], 1)
        self.assertEqual(data["verdicts"]["front bumper"]["status"], "DAMAGED")

        job_resp = self.client.get(f"/jobs/{data['job_id']}")
        self.assertEqual(job_resp.status_code, 200)
        self.assertEqual(job_resp.json()["status"], "completed")


if __name__ == "__main__":
    unittest.main()
