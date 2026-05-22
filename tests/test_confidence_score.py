from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.analysis.confidence_score import get_confidence_score, get_confidence_summary
from src.data_loader.load_mes_data import use_mes_data_override


class ConfidenceScoreTests(unittest.TestCase):
    def test_confidence_score_returns_expected_shape(self) -> None:
        result = get_confidence_score()

        self.assertIn("confidence_score", result)
        self.assertIn("data_completeness_score", result)
        self.assertIn("matching_signals_score", result)
        self.assertIn("consistency_score", result)
        self.assertIn("explanation", result)
        self.assertGreaterEqual(float(result["confidence_score"]), 0)
        self.assertLessEqual(float(result["confidence_score"]), 100)

    def test_confidence_summary_is_readable(self) -> None:
        summary = get_confidence_summary()

        self.assertIn("MES Confidence Score", summary)
        self.assertIn("Overall score:", summary)
        self.assertIn("Explanation:", summary)

    def test_missing_columns_reduce_confidence(self) -> None:
        machines = pd.DataFrame([{"machine_id": "MX1"}])
        orders = pd.DataFrame([{"order_id": "OX1", "machine_id": "MX1"}])
        logs = pd.DataFrame([{"machine_id": "MX1", "status": "Stopped"}])

        with use_mes_data_override(machines, orders, logs):
            result = get_confidence_score()

        self.assertLess(float(result["data_completeness_score"]), 70)
        self.assertIn("missing columns", str(result["explanation"]).lower())

    def test_inconsistent_machine_references_lower_consistency(self) -> None:
        machines = pd.DataFrame(
            [
                {"machine_id": "MX1", "machine_type": "Robot", "capacity": 100, "location": "Plant X"},
            ]
        )
        orders = pd.DataFrame(
            [
                {
                    "order_id": "OX1",
                    "product_id": "PX1",
                    "quantity": 25,
                    "machine_id": "MX9",
                    "start_time": "2026-03-15 08:00",
                    "end_time": "2026-03-15 12:00",
                    "status": "Running",
                }
            ]
        )
        logs = pd.DataFrame(
            [
                {"machine_id": "MX9", "timestamp": "2026-03-15 08:30", "status": "Stopped", "downtime_reason": "Unknown", "cycle_time": None},
            ]
        )

        with use_mes_data_override(machines, orders, logs):
            result = get_confidence_score()

        self.assertLess(float(result["consistency_score"]), 60)
        self.assertIn("weak alignment", str(result["explanation"]).lower())


if __name__ == "__main__":
    unittest.main()