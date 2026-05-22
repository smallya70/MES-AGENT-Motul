from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.analysis.action_recommendations import (
    get_action_recommendation_sample_output,
    get_action_recommendations,
)
from src.data_loader.load_mes_data import use_mes_data_override


class ActionRecommendationTests(unittest.TestCase):
    def test_action_recommendations_include_required_fields(self) -> None:
        recommendations = get_action_recommendations()

        self.assertGreaterEqual(len(recommendations), 4)
        for recommendation in recommendations:
            self.assertEqual(
                set(["entity_type", "entity_id", "issue", "recommendation", "priority"]).issubset(recommendation),
                True,
            )
            self.assertIn(recommendation["priority"], {"High", "Medium", "Low"})

    def test_default_data_generates_expected_order_and_machine_actions(self) -> None:
        recommendations = get_action_recommendations()
        rendered = [
            (record["entity_type"], record["entity_id"], record["recommendation"].lower())
            for record in recommendations
        ]

        self.assertIn(("order", "O1002", next(text for kind, entity, text in rendered if kind == "order" and entity == "O1002" and "alternate machine" in text)), rendered)
        self.assertTrue(
            any(
                record["entity_id"] == "O1002" and "expedite material" in record["recommendation"].lower()
                for record in recommendations
            )
        )
        self.assertTrue(
            any(
                record["entity_id"] == "O1002" and "reschedule overdue order" in record["recommendation"].lower()
                for record in recommendations
            )
        )
        self.assertTrue(
            any(
                record["entity_id"] == "M101" and "tool change" in record["recommendation"].lower()
                for record in recommendations
            )
        )

    def test_sample_output_is_readable(self) -> None:
        sample_output = get_action_recommendation_sample_output()

        self.assertIn("MES Action Recommendations", sample_output)
        self.assertIn("entity_type", sample_output)
        self.assertIn("recommendation", sample_output)

    def test_schedule_maintenance_rule_can_be_triggered(self) -> None:
        machines = pd.DataFrame(
            [
                {"machine_id": "MX9", "machine_type": "Press", "capacity": 40, "location": "Plant 9"},
            ]
        )
        orders = pd.DataFrame(
            [
                {
                    "order_id": "OX9",
                    "product_id": "PX9",
                    "quantity": 12,
                    "machine_id": "MX9",
                    "start_time": "2026-03-15 08:00",
                    "end_time": "2026-03-15 12:00",
                    "status": "Running",
                }
            ]
        )
        logs = pd.DataFrame(
            [
                {"machine_id": "MX9", "timestamp": "2026-03-15 08:00", "status": "Stopped", "downtime_reason": "Unknown", "cycle_time": None},
                {"machine_id": "MX9", "timestamp": "2026-03-15 08:10", "status": "Stopped", "downtime_reason": "Unknown", "cycle_time": None},
                {"machine_id": "MX9", "timestamp": "2026-03-15 08:20", "status": "Stopped", "downtime_reason": "Unknown", "cycle_time": None},
                {"machine_id": "MX9", "timestamp": "2026-03-15 08:30", "status": "Running", "downtime_reason": None, "cycle_time": 90},
            ]
        )

        with use_mes_data_override(machines, orders, logs):
            recommendations = get_action_recommendations()

        self.assertTrue(
            any(
                record["entity_type"] == "machine"
                and record["entity_id"] == "MX9"
                and "schedule maintenance" in record["recommendation"].lower()
                for record in recommendations
            )
        )

    def test_sparse_input_does_not_crash_recommendation_engine(self) -> None:
        machines = pd.DataFrame([{"machine_id": "MX1"}])
        orders = pd.DataFrame([{"order_id": "OX1", "machine_id": "MX1"}])
        logs = pd.DataFrame([{"machine_id": "MX1", "status": "Stopped"}])

        with use_mes_data_override(machines, orders, logs):
            recommendations = get_action_recommendations()

        self.assertIsInstance(recommendations, list)
        for recommendation in recommendations:
            self.assertIn("recommendation", recommendation)
            self.assertIn("priority", recommendation)


if __name__ == "__main__":
    unittest.main()