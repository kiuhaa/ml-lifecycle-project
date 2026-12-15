"""Проверки контракта API без запущенного MLflow."""
import json
import unittest
from uuid import UUID

import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app
from pipeline.train_models import EVAL_PATH


class StubModel:
    """Предсказуемая модель для проверки API и числа вызовов."""
    def __init__(self):
        self.calls = 0

    def predict(self, texts):
        self.calls += 1
        return ["network"] * len(texts)

    def predict_proba(self, texts):
        self.calls += 1
        return np.array([[0.8, 0.1, 0.05, 0.05]] * len(texts))


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.model = StubModel()
        self.metadata = {
            "model_name": "it-ticket-classifier",
            "model_version": "test-version",
            "run_id": "test-run",
        }
        app = create_app(self.model, self.metadata)
        self.client = TestClient(app).__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_version(self):
        response = self.client.get("/version")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.metadata)

    def test_predict(self):
        response = self.client.post("/predict", json={"text": "Не работает VPN"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["category"], "network")
        self.assertAlmostEqual(data["confidence"], 0.8)
        self.assertEqual(data["model_version"], "test-version")
        self.assertEqual(data["request_id"], response.headers["X-Request-ID"])
        UUID(data["request_id"])
        self.assertEqual(self.model.calls, 2)

    def test_invalid_input_never_calls_model(self):
        with EVAL_PATH.open(encoding="utf-8") as file:
            cases = [json.loads(line) for line in file if line.strip()]
        invalid = [case for case in cases if case["kind"] == "invalid"]
        self.assertEqual(len(invalid), 4)
        for case in invalid:
            with self.subTest(case=case["id"]):
                response = self.client.post("/predict", json=case["input"])
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["request_id"], response.headers["X-Request-ID"])
                self.assertEqual(self.model.calls, 0)

    def test_missing_field(self):
        response = self.client.post("/predict", json={})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.model.calls, 0)

    def test_no_raw_ticket_in_logs(self):
        text = "TEST_PRIVATE_DATA_123"
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            response = self.client.post("/predict", json={"text": text})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(text, "\n".join(logs.output))
        record = json.loads(logs.records[-1].getMessage())
        self.assertEqual(record["request_id"], response.json()["request_id"])
        self.assertEqual(record["model_version"], "test-version")
        self.assertEqual(record["status"], 200)
        self.assertEqual(record["input_length"], len(text))
        self.assertGreaterEqual(record["latency_ms"], 0)
