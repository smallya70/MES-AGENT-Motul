from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.analysis.root_cause_analysis import (
    build_machine_signal_frame,
    build_order_risk_frame,
    load_root_cause_inputs,
)
from src.data_loader.load_mes_data import load_mes_data
from src.tools.logging_utils import get_logger


REQUIRED_MACHINE_COLUMNS = ["machine_id", "machine_type", "capacity", "location"]
REQUIRED_ORDER_COLUMNS = ["order_id", "product_id", "quantity", "machine_id", "start_time", "end_time", "status"]
REQUIRED_LOG_COLUMNS = ["machine_id", "timestamp", "status", "downtime_reason", "cycle_time"]
LOGGER = get_logger(__name__)


def _safe_average(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _score_dataset_completeness(
    df: pd.DataFrame,
    required_columns: list[str],
    dataset_name: str,
) -> dict[str, Any]:
    existing_columns = [column for column in required_columns if column in df.columns]
    missing_columns = [column for column in required_columns if column not in df.columns]
    column_coverage = len(existing_columns) / len(required_columns) if required_columns else 1.0
    if existing_columns and not df.empty:
        non_null_ratio = float(df[existing_columns].notna().mean().mean())
    else:
        non_null_ratio = 0.0 if df.empty else 1.0
    row_presence = 1.0 if not df.empty else 0.0
    score = round(((column_coverage * 0.5) + (non_null_ratio * 0.35) + (row_presence * 0.15)) * 100, 2)
    return {
        "dataset": dataset_name,
        "score": score,
        "row_count": int(len(df.index)),
        "missing_columns": missing_columns,
        "column_coverage_pct": round(column_coverage * 100, 2),
        "non_null_pct": round(non_null_ratio * 100, 2),
    }


def calculate_source_data_completeness(
    machines: pd.DataFrame,
    production_orders: pd.DataFrame,
    machine_logs: pd.DataFrame,
) -> dict[str, Any]:
    dataset_scores = [
        _score_dataset_completeness(machines, REQUIRED_MACHINE_COLUMNS, "machines"),
        _score_dataset_completeness(production_orders, REQUIRED_ORDER_COLUMNS, "production_orders"),
        _score_dataset_completeness(machine_logs, REQUIRED_LOG_COLUMNS, "machine_logs"),
    ]
    score = round(_safe_average([float(dataset["score"]) for dataset in dataset_scores]), 2)
    missing_columns = {
        str(dataset["dataset"]): list(dataset["missing_columns"])
        for dataset in dataset_scores
        if dataset["missing_columns"]
    }
    return {
        "score": score,
        "datasets": dataset_scores,
        "missing_columns": missing_columns,
    }


def calculate_matching_signals(machine_signals: pd.DataFrame, order_risk: pd.DataFrame) -> dict[str, Any]:
    signal_checks = {
        "low_utilization_with_downtime": int(
            ((machine_signals["low_utilization"]) & (machine_signals["downtime_events"] > 0)).sum()
        ),
        "repeated_stoppages_with_reason": int(
            ((machine_signals["repeated_stoppages"]) & (machine_signals["primary_downtime_reason"] != "Unknown")).sum()
        ),
        "high_bottleneck_risk": int(machine_signals["high_bottleneck_risk"].sum()),
        "delayed_orders_with_machine_issue": int(
            (
                (order_risk["is_delayed"])
                & (
                    (order_risk["downtime_events"] > 0)
                    | (order_risk["utilization_pct"] < 50)
                    | (order_risk["high_bottleneck_risk"])
                )
            ).sum()
        ),
        "delayed_orders_with_known_reason": int(
            ((order_risk["is_delayed"]) & (order_risk["primary_downtime_reason"] != "Unknown")).sum()
        ),
    }
    total_possible_checks = (len(machine_signals.index) * 3) + (len(order_risk.index) * 2)
    matched_signal_count = int(sum(signal_checks.values()))
    score = 0.0 if total_possible_checks == 0 else round((matched_signal_count / total_possible_checks) * 100, 2)
    return {
        "score": score,
        "matched_signal_count": matched_signal_count,
        "total_possible_checks": total_possible_checks,
        "signal_checks": signal_checks,
    }


def calculate_source_consistency(
    machines: pd.DataFrame,
    production_orders: pd.DataFrame,
    machine_logs: pd.DataFrame,
    machine_signals: pd.DataFrame,
    order_risk: pd.DataFrame,
) -> dict[str, Any]:
    machine_ids = set(machines["machine_id"].astype(str).tolist())
    signal_index = machine_signals.set_index("machine_id") if not machine_signals.empty else pd.DataFrame()

    checks: list[dict[str, Any]] = []

    if not production_orders.empty:
        order_machine_ratio = float(production_orders["machine_id"].astype(str).isin(machine_ids).mean())
        checks.append(
            {
                "name": "orders_reference_known_machines",
                "score": round(order_machine_ratio * 100, 2),
            }
        )

    if not machine_logs.empty:
        log_machine_ratio = float(machine_logs["machine_id"].astype(str).isin(machine_ids).mean())
        checks.append(
            {
                "name": "logs_reference_known_machines",
                "score": round(log_machine_ratio * 100, 2),
            }
        )

    active_orders = production_orders[production_orders["status"].isin(["Running", "Planned"])].copy()
    if not active_orders.empty:
        active_order_with_logs = 0
        for row in active_orders.itertuples(index=False):
            if str(row.machine_id) in signal_index.index and _as_int(signal_index.loc[str(row.machine_id), "total_events"]) > 0:
                active_order_with_logs += 1
        active_order_log_ratio = active_order_with_logs / len(active_orders.index)
        checks.append(
            {
                "name": "active_orders_have_machine_logs",
                "score": round(active_order_log_ratio * 100, 2),
            }
        )

    running_orders = production_orders[production_orders["status"] == "Running"].copy()
    if not running_orders.empty:
        running_alignment = 0
        for row in running_orders.itertuples(index=False):
            if str(row.machine_id) in signal_index.index and _as_int(signal_index.loc[str(row.machine_id), "running_events"]) > 0:
                running_alignment += 1
        running_order_ratio = running_alignment / len(running_orders.index)
        checks.append(
            {
                "name": "running_orders_align_with_running_logs",
                "score": round(running_order_ratio * 100, 2),
            }
        )

    delayed_orders = order_risk[order_risk["is_delayed"]].copy()
    if not delayed_orders.empty:
        delayed_alignment = (
            (delayed_orders["downtime_events"] > 0)
            | (delayed_orders["utilization_pct"] < 50)
            | (delayed_orders["high_bottleneck_risk"])
        )
        checks.append(
            {
                "name": "delayed_orders_align_with_machine_issues",
                "score": round(float(delayed_alignment.mean()) * 100, 2),
            }
        )

    score = round(_safe_average([float(check["score"]) for check in checks]), 2) if checks else 0.0
    return {
        "score": score,
        "checks": checks,
    }


def build_confidence_explanation(
    completeness: dict[str, Any],
    signals: dict[str, Any],
    consistency: dict[str, Any],
) -> str:
    reasons: list[str] = []

    completeness_score = float(completeness["score"])
    signal_score = float(signals["score"])
    consistency_score = float(consistency["score"])

    if completeness_score >= 80:
        reasons.append("source data is largely complete")
    elif completeness_score >= 60:
        reasons.append("source data is usable but has some gaps")
    else:
        reasons.append("source data is incomplete or missing required fields")

    matched_signal_count = int(signals["matched_signal_count"])
    if signal_score >= 35:
        reasons.append(f"multiple corroborating MES signals were found ({matched_signal_count} matched checks)")
    elif matched_signal_count > 0:
        reasons.append(f"only a limited number of corroborating signals were found ({matched_signal_count} matched checks)")
    else:
        reasons.append("few corroborating MES signals were found across the current snapshot")

    if consistency_score >= 80:
        reasons.append("machine logs and production orders are internally consistent")
    elif consistency_score >= 60:
        reasons.append("machine logs and production orders are only partially aligned")
    else:
        reasons.append("machine logs and production orders show weak alignment")

    missing_columns = completeness["missing_columns"]
    if missing_columns:
        missing_summary = "; ".join(
            f"{dataset}: {', '.join(columns)}" for dataset, columns in missing_columns.items()
        )
        reasons.append(f"missing columns reduce confidence ({missing_summary})")

    return "Confidence is " + ", ".join(reasons) + "."


def get_confidence_score() -> dict[str, Any]:
    LOGGER.info("Analysis started: confidence score")
    try:
        raw_machines, raw_orders, raw_logs = load_mes_data()
        machines, production_orders, machine_logs = load_root_cause_inputs()
        machine_signals = build_machine_signal_frame(machines, production_orders, machine_logs)
        order_risk = build_order_risk_frame(production_orders, machine_signals)

        completeness = calculate_source_data_completeness(raw_machines, raw_orders, raw_logs)
        signals = calculate_matching_signals(machine_signals, order_risk)
        consistency = calculate_source_consistency(machines, production_orders, machine_logs, machine_signals, order_risk)

        confidence_score = round(
            (float(completeness["score"]) * 0.4)
            + (float(signals["score"]) * 0.25)
            + (float(consistency["score"]) * 0.35),
            2,
        )
        confidence_score = max(0.0, min(100.0, confidence_score))

        result = {
            "confidence_score": confidence_score,
            "data_completeness_score": float(completeness["score"]),
            "matching_signals_score": float(signals["score"]),
            "consistency_score": float(consistency["score"]),
            "explanation": build_confidence_explanation(completeness, signals, consistency),
            "details": {
                "data_completeness": completeness,
                "matching_signals": signals,
                "consistency": consistency,
            },
        }
    except Exception:
        LOGGER.exception("Analysis failed: confidence score")
        raise
    LOGGER.info("Analysis completed: confidence score (%.2f)", float(result["confidence_score"]))
    return result


def get_confidence_summary(result: dict[str, Any] | None = None) -> str:
    confidence_result = get_confidence_score() if result is None else result
    return (
        "MES Confidence Score\n"
        "====================\n"
        f"Overall score: {float(confidence_result['confidence_score']):.2f}/100\n"
        f"Data completeness: {float(confidence_result['data_completeness_score']):.2f}\n"
        f"Matching signals: {float(confidence_result['matching_signals_score']):.2f}\n"
        f"Consistency: {float(confidence_result['consistency_score']):.2f}\n"
        f"Explanation: {confidence_result['explanation']}"
    )


def main() -> None:
    result = get_confidence_score()
    print(get_confidence_summary(result))
    print()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()