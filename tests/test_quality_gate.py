"""Реальные модели и фиксированный eval, без подмены метрики."""
import unittest

from pipeline.quality_gate import validate
from pipeline.train_models import build_models, load_data, MIN_F1


class QualityGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train, _ = load_data()
        cls.results = {}
        for variant, model in build_models().items():
            model.fit(train["text"], train["category"])
            cls.results[variant] = validate(model)

    def test_candidate_passes_gate(self):
        report = self.results["candidate"]
        self.assertGreaterEqual(report["macro_f1"], MIN_F1)
        self.assertTrue(report["invalid_pass"])
        self.assertTrue(report["valid_api_pass"])
        self.assertTrue(report["passed"])

    def test_baseline_is_blocked(self):
        report = self.results["baseline"]
        self.assertLess(report["macro_f1"], MIN_F1)
        self.assertFalse(report["passed"])
