"""
Tests for FastAPI endpoints.
"""
import os
import sys
import unittest
from fastapi.testclient import TestClient

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_check(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["version"], "2.0.0")

    def test_verdicts_not_found(self):
        resp = self.client.get("/verdicts?output_dir=non_existent_dir_12345")
        self.assertEqual(resp.status_code, 404)

    def test_analyze_invalid_dir(self):
        resp = self.client.post("/analyze", json={
            "base_dir": "/non_existent_folder_abc",
            "vehicle": "truck",
            "max_images": 1
        })
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
