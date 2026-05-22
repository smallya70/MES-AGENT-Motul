from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.analysis.machine_utilization import (
    get_bottleneck_machines,
    get_downtime_summary,
    get_machine_utilization,
    get_schedule_risk_orders,
)
from src.data_loader.load_mes_data import use_mes_data_override


class MachineUtilizationAnalysisTests(unittest.TestCase):
    def test_machine_utilization_contains_machine_and_order_context(self) -> None:
        records = get_machine_utilization()
        by_machine = {record["machine_id"]: record for record in records}

        self.assertEqual(set(by_machine), {"M101", "M102", "M103"})
        self.assertEqual(by_machine["M101"]["machine_type"], "CNC")
        self.assertEqual(by_machine["M102"]["latest_order_status"], "Planned")
        self.assertEqual(by_machine["M102"]["open_order_count"], 1)
        self.assertEqual(by_machine["M102"]["utilization_pct"], 0.0)
        self.assertEqual(by_machine["M103"]["latest_order_status"], "Completed")
        self.assertFalse(by_machine["M103"]["has_log_data"])

    def test_downtime_summary_contains_metadata(self) -> None:
        records = get_downtime_summary()
        first_record = records[0]

        self.assertIn("machine_type", first_record)
        self.assertIn("location", first_record)
        self.assertIn("latest_order_status", first_record)
        self.assertEqual(len(records), 2)

    def test_bottleneck_ranking_prioritizes_open_order_pressure(self) -> None:
        records = get_bottleneck_machines()

        self.assertEqual(records[0]["machine_id"], "M102")
        self.assertGreater(records[0]["bottleneck_score"], records[1]["bottleneck_score"])
        self.assertEqual(records[-1]["machine_id"], "M103")
        self.assertEqual(records[-1]["bottleneck_score"], 0)

    def test_schedule_risk_orders_flags_late_open_work(self) -> None:
        records = get_schedule_risk_orders()

        self.assertEqual(records[0]["order_id"], "O1002")
        self.assertTrue(records[0]["is_late"])
        self.assertEqual(records[0]["risk_level"], "High")
        self.assertEqual(records[-1]["order_id"], "O1003")
        self.assertEqual(records[-1]["schedule_risk_score"], 0)

    def test_data_override_changes_analysis_output(self) -> None:
        machines = pd.DataFrame(
            [
                {"machine_id": "MX1", "machine_type": "Robot", "capacity": 120, "location": "PlantX"},
            ]
        )
        orders = pd.DataFrame(
            [
                {
                    "order_id": "OX1",
                    "product_id": "PX1",
                    "quantity": 10,
                    "machine_id": "MX1",
                    "start_time": "2026-03-16 08:00",
                    "end_time": "2026-03-16 09:00",
                    "status": "Running",
                }
            ]
        )
        logs = pd.DataFrame(
            [
                {"machine_id": "MX1", "timestamp": "08:00", "status": "Running", "downtime_reason": None, "cycle_time": 30},
            ]
        )

        with use_mes_data_override(machines, orders, logs):
            records = get_machine_utilization()

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["machine_id"], "MX1")
        self.assertEqual(records[0]["latest_order_id"], "OX1")


if __name__ == "__main__":
    unittest.main()