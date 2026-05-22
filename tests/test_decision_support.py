from __future__ import annotations

import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.analysis.decision_support import get_root_cause_recommendations


class DecisionSupportTests(unittest.TestCase):
    def test_root_cause_recommendations_return_business_actions(self) -> None:
        recommendations = get_root_cause_recommendations()
        by_machine = {recommendation["machine_id"]: recommendation for recommendation in recommendations}

        self.assertGreaterEqual(len(recommendations), 2)
        self.assertIn("M102", by_machine)
        self.assertEqual(by_machine["M102"]["issue_category"], "Material Availability")
        self.assertIn("material", by_machine["M102"]["recommended_action"].lower())
        self.assertIn("Order", by_machine["M102"]["business_impact"])

    def test_root_cause_recommendations_include_owner_and_evidence(self) -> None:
        recommendation = get_root_cause_recommendations()[0]

        self.assertIn("recommended_owner", recommendation)
        self.assertIn("evidence", recommendation)
        self.assertIn(recommendation["severity"], {"High", "Medium", "Low"})


if __name__ == "__main__":
    unittest.main()