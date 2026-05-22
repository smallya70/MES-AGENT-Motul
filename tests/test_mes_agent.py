from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.agents.mes_agent import (
    _build_confidence_cli_summary,
    ask_mes_agent,
    ask_mes_agent_detailed,
    format_response,
    get_action_recommendations,
    get_bottleneck_ranking,
    get_bottleneck_machines,
    get_confidence_score,
    get_downtime_summary,
    get_machine_utilization,
    get_root_cause_analysis,
    get_root_cause_summary,
    get_root_cause_recommendations,
    get_schedule_risk_orders,
)


class FakeAgent:
    def __init__(self) -> None:
        self.messages = None

    def invoke(self, payload: dict[str, object]) -> dict[str, object]:
        self.messages = payload["messages"]
        return {
            "messages": [
                SimpleNamespace(tool_calls=[{"id": "call-1", "name": "get_schedule_risk_orders", "args": {}}]),
                SimpleNamespace(type="tool", tool_call_id="call-1", name="get_schedule_risk_orders", content="[]"),
                SimpleNamespace(
                    content=(
                        '{"short_answer": "Synthetic MES answer", '
                        '"evidence": "Synthetic evidence", '
                        '"root_cause": "Synthetic root cause", '
                        '"recommended_action": "Synthetic action"}'
                    )
                ),
            ]
        }


class MesAgentTests(unittest.TestCase):
    def test_tool_wrappers_return_json(self) -> None:
        utilization = json.loads(get_machine_utilization.invoke({}))
        downtime = json.loads(get_downtime_summary.invoke({}))
        bottleneck_ranking = json.loads(get_bottleneck_ranking.invoke({}))
        bottlenecks = json.loads(get_bottleneck_machines.invoke({}))
        schedule_risk = json.loads(get_schedule_risk_orders.invoke({}))
        confidence = json.loads(get_confidence_score.invoke({}))
        root_cause_analysis = json.loads(get_root_cause_analysis.invoke({}))
        root_cause_summary = json.loads(get_root_cause_summary.invoke({}))
        root_cause = json.loads(get_root_cause_recommendations.invoke({}))
        actions = json.loads(get_action_recommendations.invoke({}))
        root_cause_by_machine = {record["machine_id"]: record for record in root_cause}

        self.assertEqual(utilization[0]["machine_id"], "M102")
        self.assertEqual(downtime[0]["machine_id"], "M101")
        self.assertEqual(bottleneck_ranking[0]["machine_id"], "M102")
        self.assertEqual(bottlenecks[0]["machine_id"], "M102")
        self.assertEqual(schedule_risk[0]["order_id"], "O1002")
        self.assertIn("confidence_score", confidence)
        self.assertIn("explanation", confidence)
        self.assertTrue(any(record["root_cause_type"] == "High Bottleneck Risk" for record in root_cause_analysis))
        self.assertIn("summary", root_cause_summary)
        self.assertIn("findings", root_cause_summary)
        self.assertIn("M102", root_cause_by_machine)
        self.assertTrue(any(record["entity_id"] == "O1002" for record in actions))

    def test_ask_mes_agent_uses_system_and_user_messages(self) -> None:
        fake_agent = FakeAgent()

        with patch("src.agents.mes_agent.build_mes_agent", return_value=fake_agent) as build_agent:
            response = ask_mes_agent("Why is production slow?", model_name="gpt-4o")

        self.assertIn("Short answer: Synthetic MES answer", response)
        build_agent.assert_called_once_with(model_name="gpt-4o")
        self.assertIsNotNone(fake_agent.messages)
        self.assertEqual(len(fake_agent.messages), 1)
        self.assertEqual(fake_agent.messages[0]["content"], "Why is production slow?")

    def test_ask_mes_agent_detailed_returns_tool_trace(self) -> None:
        fake_agent = FakeAgent()

        with patch("src.agents.mes_agent.build_mes_agent", return_value=fake_agent):
            result = ask_mes_agent_detailed("Which orders are late?", model_name="gpt-4o")

        self.assertEqual(result["structured_response"]["short_answer"], "Synthetic MES answer")
        self.assertIn("Evidence: Synthetic evidence", result["response"])
        self.assertEqual(len(result["tool_trace"]), 1)
        self.assertEqual(result["tool_trace"][0]["tool_name"], "get_schedule_risk_orders")

    def test_format_response_outputs_readable_sections(self) -> None:
        formatted = format_response(
            "Show downtime summary",
            "Short answer: M102 is blocked by material shortage.\n\nEvidence: one stopped event.\n\nRoot cause: material shortage.\n\nRecommended action: expedite material.",
            confidence_summary=(
                "Overall score: 82.00/100\n"
                "Data completeness: 90.00\n"
                "Matching signals: 70.00\n"
                "Consistency: 85.00\n"
                "Explanation: source data is largely complete."
            ),
        )

        self.assertIn("MES Agent Response", formatted)
        self.assertIn("Question: Show downtime summary", formatted)
        self.assertIn("Answer:", formatted)
        self.assertIn("Recommended action", formatted)
        self.assertIn("Analysis Confidence:", formatted)
        self.assertIn("Overall score: 82.00/100", formatted)

    def test_build_confidence_cli_summary_is_readable(self) -> None:
        summary = _build_confidence_cli_summary()

        self.assertIn("Overall score:", summary)
        self.assertIn("Data completeness:", summary)
        self.assertIn("Matching signals:", summary)
        self.assertIn("Consistency:", summary)
        self.assertIn("Explanation:", summary)


if __name__ == "__main__":
    unittest.main()