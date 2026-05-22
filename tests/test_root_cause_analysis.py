from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.analysis.root_cause_analysis import get_root_cause_analysis, get_root_cause_summary
from src.data_loader.load_mes_data import use_mes_data_override


class RootCauseAnalysisTests(unittest.TestCase):
    def test_detects_high_bottleneck_risk_for_zero_utilization_machine(self) -> None:
        analysis_df = get_root_cause_analysis()
        matching_rows = analysis_df[
            (analysis_df["machine_id"] == "M102") & (analysis_df["root_cause_type"] == "High Bottleneck Risk")
        ]

        self.assertFalse(matching_rows.empty)
        self.assertEqual(matching_rows.iloc[0]["severity"], "High")
        self.assertEqual(matching_rows.iloc[0]["bottleneck_risk"], "High")

    def test_marks_past_due_non_completed_orders_as_delayed(self) -> None:
        analysis_df = get_root_cause_analysis()
        delayed_orders = analysis_df[analysis_df["root_cause_type"] == "Order Delay Risk"]

        self.assertIn("O1001", delayed_orders["order_id"].tolist())
        self.assertIn("O1002", delayed_orders["order_id"].tolist())

    def test_returns_readable_text_summary(self) -> None:
        summary = get_root_cause_summary()

        self.assertIn("MES Root Cause Summary", summary)
        self.assertIn("High Bottleneck Risk", summary)
        self.assertIn("Evidence:", summary)

    def test_handles_missing_columns_safely(self) -> None:
        machines = pd.DataFrame([{"machine_id": "MX1"}])
        orders = pd.DataFrame([{"order_id": "OX1", "machine_id": "MX1"}])
        logs = pd.DataFrame([{"machine_id": "MX1", "status": "Stopped"}])

        with use_mes_data_override(machines, orders, logs):
            analysis_df = get_root_cause_analysis()

        self.assertIsInstance(analysis_df, pd.DataFrame)
        self.assertIn("machine_id", analysis_df.columns)


if __name__ == "__main__":
    unittest.main()