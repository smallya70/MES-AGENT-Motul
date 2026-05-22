from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from textwrap import indent
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

SYSTEM_PROMPT = (
    "You are an MES operations analyst. You must use the available tools for MES business facts "
    "and calculations, and you must not invent calculations outside tool outputs. The Python tools "
    "already contain the business logic; your job is limited to choosing relevant tools, citing the "
    "results, and explaining them clearly. When comparing machines, name the machine IDs and cite "
    "the relevant utilization, downtime, bottleneck, location, and order-status evidence from tool "
    "results when available. Use the schedule-risk tool whenever the question asks about late orders, "
    "schedule risk, or on-time delivery. Use the root-cause summary and action recommendation tools "
    "whenever the question asks for causes, corrective actions, or next steps. Use the confidence-score "
    "tool whenever the question asks about confidence, reliability, data quality, or how much the user "
    "should trust the current MES analysis. Treat machines with no "
    "active orders and no log data as lower priority than machines with open orders or confirmed downtime. "
    "If data is sparse, say so explicitly. Return the final answer as JSON with exactly these string fields: "
    "short_answer, evidence, root_cause, recommended_action. Keep each field concise and business-readable."
)

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from src.analysis.action_recommendations import get_action_recommendations as analyze_action_recommendations
from src.analysis.confidence_score import get_confidence_score as analyze_confidence_score
from src.analysis.decision_support import get_root_cause_recommendations as analyze_root_cause_recommendations
from src.analysis.machine_utilization import (
    get_bottleneck_machines as analyze_bottleneck_ranking,
    get_downtime_summary as analyze_downtime_summary,
    get_machine_utilization as analyze_machine_utilization,
    get_schedule_risk_orders as analyze_schedule_risk_orders,
)
from src.analysis.root_cause_analysis import get_root_cause_analysis as analyze_root_cause_analysis, run_root_cause_analysis
from src.tools.logging_utils import get_logger


AVAILABLE_MODELS = ["gpt-4o", "gpt-4", "gpt-4o-mini"]
ANSWER_FIELDS = ["short_answer", "evidence", "root_cause", "recommended_action"]
LOGGER = get_logger(__name__)


def _to_json(data: Any) -> str:
    return json.dumps(data, indent=2)


def _run_tool(tool_name: str, callback: Any) -> str:
    LOGGER.info("Agent tool called: %s", tool_name)
    try:
        result = callback()
    except Exception:
        LOGGER.exception("Agent tool failed: %s", tool_name)
        raise
    LOGGER.info("Agent tool completed: %s", tool_name)
    return _to_json(result)


@tool
def get_machine_utilization() -> str:
    """Return machine utilization plus machine metadata and current production-order context."""
    return _run_tool("get_machine_utilization", analyze_machine_utilization)


@tool
def get_downtime_summary() -> str:
    """Return downtime counts by machine and reason with machine metadata and order context."""
    return _run_tool("get_downtime_summary", analyze_downtime_summary)


@tool
def get_bottleneck_ranking() -> str:
    """Return bottleneck ranking using downtime, utilization, cycle time, and order load."""
    return _run_tool("get_bottleneck_ranking", analyze_bottleneck_ranking)


@tool
def get_bottleneck_machines() -> str:
    """Backward-compatible alias for bottleneck ranking."""
    return get_bottleneck_ranking.invoke({})


@tool
def get_schedule_risk_orders() -> str:
    """Return per-order schedule risk, including late orders and delivery risk drivers."""
    return _run_tool("get_schedule_risk_orders", analyze_schedule_risk_orders)


@tool
def get_root_cause_recommendations() -> str:
    """Return deterministic root-cause findings and recommended actions for MES issues."""
    return _run_tool("get_root_cause_recommendations", analyze_root_cause_recommendations)


@tool
def get_root_cause_analysis() -> str:
    """Return structured root-cause findings for machines and orders with severity and evidence."""
    return _run_tool("get_root_cause_analysis", lambda: analyze_root_cause_analysis().to_dict(orient="records"))


@tool
def get_root_cause_summary() -> str:
    """Return a structured root-cause summary plus the detailed findings behind it."""
    def _build_root_cause_payload() -> dict[str, Any]:
        findings, summary = run_root_cause_analysis()
        return {
            "summary": summary,
            "findings": findings.to_dict(orient="records"),
        }

    return _run_tool(
        "get_root_cause_summary",
        _build_root_cause_payload,
    )


@tool
def get_action_recommendations() -> str:
    """Return deterministic MES action recommendations with entity, issue, priority, and evidence."""
    return _run_tool("get_action_recommendations", analyze_action_recommendations)


@tool
def get_confidence_score() -> str:
    """Return confidence scoring for the current MES analysis, including completeness, consistency, and explanation."""
    return _run_tool("get_confidence_score", analyze_confidence_score)


TOOLS = [
    get_machine_utilization,
    get_downtime_summary,
    get_bottleneck_ranking,
    get_bottleneck_machines,
    get_schedule_risk_orders,
    get_root_cause_analysis,
    get_root_cause_summary,
    get_root_cause_recommendations,
    get_action_recommendations,
    get_confidence_score,
]


def _default_structured_response() -> dict[str, str]:
    return {
        "short_answer": "No answer generated.",
        "evidence": "No supporting evidence was returned.",
        "root_cause": "No root cause identified.",
        "recommended_action": "No recommended action available.",
    }


def _coerce_structured_response(payload: Any) -> dict[str, str]:
    structured = _default_structured_response()
    if not isinstance(payload, dict):
        return structured
    for field in ANSWER_FIELDS:
        value = payload.get(field)
        if isinstance(value, str) and value.strip():
            structured[field] = value.strip()
    return structured


def _extract_json_payload(text: str) -> dict[str, str]:
    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if len(lines) >= 3:
            candidate = "\n".join(lines[1:-1]).strip()
    try:
        return _coerce_structured_response(json.loads(candidate))
    except json.JSONDecodeError:
        return _default_structured_response()


def _parse_structured_response(text: str) -> dict[str, str]:
    structured = _extract_json_payload(text)
    if structured != _default_structured_response() or text.strip().startswith("{") or text.strip().startswith("```"):
        return structured

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    fallback = _default_structured_response()
    for line in lines:
        normalized = line.lower()
        if normalized.startswith("short answer:"):
            fallback["short_answer"] = line.split(":", 1)[1].strip()
        elif normalized.startswith("evidence:"):
            fallback["evidence"] = line.split(":", 1)[1].strip()
        elif normalized.startswith("root cause:"):
            fallback["root_cause"] = line.split(":", 1)[1].strip()
        elif normalized.startswith("recommended action:"):
            fallback["recommended_action"] = line.split(":", 1)[1].strip()
    if fallback == _default_structured_response() and text.strip():
        fallback["short_answer"] = text.strip()
    return fallback


def _format_structured_answer(structured_response: dict[str, str]) -> str:
    return (
        f"Short answer: {structured_response['short_answer']}\n\n"
        f"Evidence: {structured_response['evidence']}\n\n"
        f"Root cause: {structured_response['root_cause']}\n\n"
        f"Recommended action: {structured_response['recommended_action']}"
    )


def _message_content_as_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return str(content)


def _extract_tool_trace(messages: list[Any]) -> list[dict[str, Any]]:
    trace_by_id: dict[str, dict[str, Any]] = {}
    trace_sequence: list[dict[str, Any]] = []

    for message in messages:
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls is None and isinstance(message, dict):
            tool_calls = message.get("tool_calls")
        if not tool_calls:
            continue
        for tool_call in tool_calls:
            tool_call_id = tool_call.get("id", f"trace-{len(trace_sequence)}")
            entry = {
                "tool_call_id": tool_call_id,
                "tool_name": tool_call.get("name", "unknown"),
                "tool_args": tool_call.get("args", {}),
                "tool_output": "",
            }
            trace_by_id[tool_call_id] = entry
            trace_sequence.append(entry)

    for message in messages:
        message_type = getattr(message, "type", None)
        tool_call_id = getattr(message, "tool_call_id", None)
        tool_name = getattr(message, "name", None)
        content = getattr(message, "content", None)
        if isinstance(message, dict):
            message_type = message.get("type", message_type)
            tool_call_id = message.get("tool_call_id", tool_call_id)
            tool_name = message.get("name", tool_name)
            content = message.get("content", content)
        if message_type == "tool" and tool_call_id in trace_by_id:
            trace_by_id[tool_call_id]["tool_name"] = tool_name or trace_by_id[tool_call_id]["tool_name"]
            trace_by_id[tool_call_id]["tool_output"] = _message_content_as_text(content)

    return trace_sequence


def build_mes_agent(model_name: str = "gpt-4o"):
    if not os.getenv("OPENAI_API_KEY"):
        LOGGER.error("MES agent build failed because OPENAI_API_KEY is not set")
        raise EnvironmentError("OPENAI_API_KEY is not set.")
    if model_name not in AVAILABLE_MODELS:
        LOGGER.error("MES agent build failed due to unsupported model: %s", model_name)
        raise ValueError(f"Unsupported model '{model_name}'. Choose from: {', '.join(AVAILABLE_MODELS)}")
    LOGGER.info("Building MES agent with model %s", model_name)
    model = ChatOpenAI(model=model_name, temperature=0)
    return create_agent(model=model, tools=TOOLS, system_prompt=SYSTEM_PROMPT)


def ask_mes_agent_detailed(question: str, model_name: str = "gpt-4o") -> dict[str, Any]:
    LOGGER.info("Agent execution started for question: %s", question)
    try:
        agent = build_mes_agent(model_name=model_name)
        result = agent.invoke(
            {
                "messages": [
                    {"role": "user", "content": question},
                ]
            }
        )
        messages = result["messages"]
        final_message = messages[-1]
        if isinstance(final_message, dict):
            final_content = final_message.get("content", "")
        else:
            final_content = getattr(final_message, "content", "")
        response_text = _message_content_as_text(final_content)
        structured_response = _parse_structured_response(response_text)
        agent_result = {
            "response": _format_structured_answer(structured_response),
            "structured_response": structured_response,
            "tool_trace": _extract_tool_trace(messages),
        }
    except Exception:
        LOGGER.exception("Agent execution failed for question: %s", question)
        raise
    LOGGER.info("Agent execution completed for question: %s", question)
    return agent_result


def ask_mes_agent(question: str, model_name: str = "gpt-4o") -> str:
    return str(ask_mes_agent_detailed(question, model_name=model_name)["response"])


def _build_confidence_cli_summary() -> str:
    confidence = analyze_confidence_score()
    return (
        f"Overall score: {float(confidence['confidence_score']):.2f}/100\n"
        f"Data completeness: {float(confidence['data_completeness_score']):.2f}\n"
        f"Matching signals: {float(confidence['matching_signals_score']):.2f}\n"
        f"Consistency: {float(confidence['consistency_score']):.2f}\n"
        f"Explanation: {confidence['explanation']}"
    )


def format_response(question: str, response: str, confidence_summary: str | None = None) -> str:
    formatted = f"MES Agent Response\n{'=' * 18}\nQuestion: {question}\n\nAnswer:\n{indent(response.strip(), '  ')}"
    if confidence_summary:
        formatted += f"\n\nAnalysis Confidence:\n{indent(confidence_summary.strip(), '  ')}"
    return formatted


def run_cli_smoke_test(model_name: str = "gpt-4o") -> None:
    test_questions = [
        "Which machine is currently the main bottleneck?",
        "Which orders are at schedule risk?",
        "What action should operations take right now?",
    ]
    for index, question in enumerate(test_questions, start=1):
        print(f"\nSmoke Test {index}\n{'-' * 12}")
        try:
            response = ask_mes_agent(question=question, model_name=model_name)
            confidence_summary = _build_confidence_cli_summary()
        except EnvironmentError as exc:
            print(f"Configuration error: {exc}")
            print("Set OPENAI_API_KEY before running the MES agent.")
            return
        except ValueError as exc:
            print(f"Configuration error: {exc}")
            return
        print(format_response(question, response, confidence_summary=confidence_summary))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the MES LangChain agent a question.")
    parser.add_argument("question", nargs="?", help="Natural language MES question to answer.")
    parser.add_argument(
        "--model",
        default="gpt-4o",
        help="OpenAI chat model to use: gpt-4o, gpt-4, or gpt-4o-mini.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a small CLI smoke test with a few MES questions.",
    )
    parser.add_argument(
        "--show-confidence-only",
        action="store_true",
        help="Print the current MES analysis confidence summary without calling the LLM.",
    )
    args = parser.parse_args()

    if args.smoke_test:
        run_cli_smoke_test(model_name=args.model)
        return
    if args.show_confidence_only:
        try:
            print(_build_confidence_cli_summary())
        except FileNotFoundError as exc:
            print(f"Data error: {exc}")
        except ValueError as exc:
            print(f"Data error: {exc}")
        return
    if not args.question:
        parser.error("question is required unless --smoke-test or --show-confidence-only is used")

    try:
        response = ask_mes_agent(question=args.question, model_name=args.model)
        confidence_summary = _build_confidence_cli_summary()
    except EnvironmentError as exc:
        print(f"Configuration error: {exc}")
        print("Set OPENAI_API_KEY before running the MES agent.")
        return
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return

    print(format_response(args.question, response, confidence_summary=confidence_summary))


if __name__ == "__main__":
    main()
