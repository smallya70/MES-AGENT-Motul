from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.analysis.machine_utilization import (
    get_bottleneck_machines,
    get_downtime_summary,
    get_machine_utilization,
    get_schedule_risk_orders,
)


DOWNTIME_REASON_ACTIONS: dict[str, dict[str, str]] = {
    "Material Shortage": {
        "category": "Material Availability",
        "root_cause": "Material supply is not available at the machine when production needs it.",
        "action": "Escalate material replenishment for the affected order and confirm line-side availability before restart.",
        "owner": "Materials Planner",
    },
    "Tool Change": {
        "category": "Setup Loss",
        "root_cause": "Tool change and setup activity are consuming productive machine time.",
        "action": "Review setup sequencing, pre-stage tooling, and shorten changeover time on the constrained machine.",
        "owner": "Production Supervisor",
    },
    "Unknown": {
        "category": "Unclassified Downtime",
        "root_cause": "Downtime is recorded without a clear operational reason.",
        "action": "Validate the downtime code with the line team and update the event reason before taking corrective action.",
        "owner": "Shift Lead",
    },
}


def _records_to_frame(records: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(records)


def _classify_severity(score: float) -> str:
    if score >= 10:
        return "High"
    if score >= 5:
        return "Medium"
    return "Low"


def _priority_rank(severity: str) -> int:
    if severity == "High":
        return 1
    if severity == "Medium":
        return 2
    return 3


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _as_text(value: Any) -> str:
    return "" if value is None else str(value)


def _default_rule(status: str, is_late: bool, has_log_data: bool, utilization_pct: float) -> dict[str, str]:
    if is_late and status == "Planned":
        return {
            "category": "Schedule Adherence",
            "root_cause": "The order has passed its due time but has not started on the assigned machine.",
            "action": "Re-sequence the order immediately or move it to alternate capacity if available.",
            "owner": "Production Planner",
        }
    if status == "Running" and utilization_pct < 50:
        return {
            "category": "Low Throughput",
            "root_cause": "The order is in progress but the machine is producing below expected utilization.",
            "action": "Check for micro-stops, speed loss, and operator constraints on the running machine.",
            "owner": "Operations Engineer",
        }
    if not has_log_data:
        return {
            "category": "Data Quality",
            "root_cause": "The machine has active planning context but no recent MES log signal.",
            "action": "Verify telemetry ingestion and confirm actual machine status on the floor.",
            "owner": "MES Analyst",
        }
    return {
        "category": "Flow Constraint",
        "root_cause": "The machine is limiting order flow because demand and machine performance are out of balance.",
        "action": "Review the bottleneck machine plan and relieve load with schedule or staffing adjustments.",
        "owner": "Production Supervisor",
    }


def get_root_cause_recommendations() -> list[dict[str, Any]]:
    schedule_risk = _records_to_frame(
        get_schedule_risk_orders(),
        [
            "order_id",
            "machine_id",
            "status",
            "is_late",
            "utilization_pct",
            "downtime_events",
            "schedule_risk_score",
            "risk_level",
            "schedule_risk_reason",
        ],
    )
    bottlenecks = _records_to_frame(
        get_bottleneck_machines(),
        [
            "machine_id",
            "machine_type",
            "location",
            "latest_order_id",
            "latest_order_status",
            "open_order_count",
            "downtime_events",
            "utilization_pct",
            "bottleneck_score",
            "bottleneck_reason",
        ],
    )
    downtime = _records_to_frame(
        get_downtime_summary(),
        ["machine_id", "downtime_reason", "downtime_events"],
    )
    utilization = _records_to_frame(
        get_machine_utilization(),
        ["machine_id", "machine_type", "location", "has_log_data"],
    )

    if schedule_risk.empty and bottlenecks.empty:
        return []

    primary_downtime = pd.DataFrame(columns=["machine_id", "downtime_reason"])
    if not downtime.empty:
        primary_downtime = downtime.sort_values(
            by=["downtime_events", "machine_id", "downtime_reason"],
            ascending=[False, True, True],
        ).drop_duplicates(subset=["machine_id"])[["machine_id", "downtime_reason"]]

    root_causes: list[dict[str, Any]] = []
    covered_machines: set[str] = set()

    if not schedule_risk.empty:
        schedule_context = schedule_risk.merge(primary_downtime, on="machine_id", how="left").merge(
            utilization[["machine_id", "has_log_data"]], on="machine_id", how="left"
        )
        schedule_context["downtime_reason"] = schedule_context["downtime_reason"].fillna("Unknown")
        schedule_context["has_log_data"] = schedule_context["has_log_data"].fillna(False)

        for row in schedule_context.itertuples(index=False):
            schedule_risk_score = _as_float(row.schedule_risk_score)
            utilization_pct = _as_float(row.utilization_pct)
            risk_level = _as_text(row.risk_level).lower() or "low"
            if schedule_risk_score <= 0:
                continue
            rule = DOWNTIME_REASON_ACTIONS.get(str(row.downtime_reason), None)
            if rule is None:
                rule = _default_rule(
                    status=str(row.status),
                    is_late=bool(row.is_late),
                    has_log_data=bool(row.has_log_data),
                    utilization_pct=utilization_pct,
                )
            severity = _classify_severity(schedule_risk_score)
            covered_machines.add(str(row.machine_id))
            root_causes.append(
                {
                    "scope": "Order",
                    "severity": severity,
                    "priority_rank": _priority_rank(severity),
                    "machine_id": str(row.machine_id),
                    "order_id": str(row.order_id),
                    "issue_category": rule["category"],
                    "likely_root_cause": rule["root_cause"],
                    "business_impact": (
                        f"Order {row.order_id} is {risk_level} risk on machine {row.machine_id} "
                        f"with score {schedule_risk_score:.2f}."
                    ),
                    "recommended_action": rule["action"],
                    "recommended_owner": rule["owner"],
                    "evidence": str(row.schedule_risk_reason),
                }
            )

    if not bottlenecks.empty:
        bottleneck_context = bottlenecks.merge(primary_downtime, on="machine_id", how="left")
        bottleneck_context["downtime_reason"] = bottleneck_context["downtime_reason"].fillna("Unknown")

        for row in bottleneck_context.itertuples(index=False):
            bottleneck_score = _as_float(row.bottleneck_score)
            utilization_pct = _as_float(row.utilization_pct)
            if str(row.machine_id) in covered_machines:
                continue
            if bottleneck_score <= 0:
                continue
            rule = DOWNTIME_REASON_ACTIONS.get(str(row.downtime_reason), None)
            if rule is None:
                rule = _default_rule(
                    status=str(row.latest_order_status),
                    is_late=False,
                    has_log_data=True,
                    utilization_pct=utilization_pct,
                )
            severity = _classify_severity(bottleneck_score)
            root_causes.append(
                {
                    "scope": "Machine",
                    "severity": severity,
                    "priority_rank": _priority_rank(severity),
                    "machine_id": str(row.machine_id),
                    "order_id": str(row.latest_order_id),
                    "issue_category": rule["category"],
                    "likely_root_cause": rule["root_cause"],
                    "business_impact": (
                        f"Machine {row.machine_id} is constraining production flow with bottleneck score "
                        f"{bottleneck_score:.2f}."
                    ),
                    "recommended_action": rule["action"],
                    "recommended_owner": rule["owner"],
                    "evidence": str(row.bottleneck_reason),
                }
            )

    result = pd.DataFrame(root_causes)
    if result.empty:
        return []
    result = result.sort_values(
        by=["priority_rank", "severity", "machine_id", "order_id"],
        ascending=[True, True, True, True],
    ).drop(columns=["priority_rank"])
    return cast(list[dict[str, Any]], result.to_dict(orient="records"))


def main() -> None:
    recommendations = get_root_cause_recommendations()
    if not recommendations:
        print("No root-cause recommendations available.")
        return
    print(pd.DataFrame(recommendations).to_string(index=False))


if __name__ == "__main__":
    main()