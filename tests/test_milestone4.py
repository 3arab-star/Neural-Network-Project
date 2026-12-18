"""Smoke-test the saved raw-input pipeline and local demo."""

import threading
import unittest
from functools import partial
from http.server import HTTPServer
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from app.demo import DemoHandler
from src.data import FEATURE_COLUMNS
from src.milestone4_predict import load_predictor, predict_rows

ROOT = Path(__file__).resolve().parents[1]


class Milestone4SmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = load_predictor(ROOT / "milestone4" / "model")
        cls.raw = pd.read_csv(ROOT / "app" / "example.csv").iloc[0].to_dict()

    def test_raw_prediction(self):
        result = predict_rows(pd.DataFrame([self.raw]), *self.predictor).iloc[0]
        self.assertIn(result.prediction, ("yes", "no"))
        self.assertTrue(0 <= result.subscription_score <= 1)
        self.assertTrue(0 <= result.confidence <= 1)

    def test_demo(self):
        template = (ROOT / "app" / "index.html").read_text(encoding="utf-8")
        handler = partial(DemoHandler, predictor=self.predictor, defaults=self.raw, template=template)
        with HTTPServer(("127.0.0.1", 0), handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/"
                with urlopen(url, timeout=30) as response:
                    self.assertEqual(response.status, 200)
                body = urlencode({key: self.raw[key] for key in FEATURE_COLUMNS}).encode()
                with urlopen(url, data=body, timeout=60) as response:
                    self.assertIn("Prediction", response.read().decode())
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
