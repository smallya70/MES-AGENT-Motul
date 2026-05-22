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
from src.tools.logging_utils import get_logger


OUTPUT_COLUMNS = [
    "entity_type",
    "entity_id",
    "issue",
    "recommendation",
    "priority",
    "machine_id",
    "order_id",
    "source",
    "evidence",
]
LOGGER = get_logger(__name__)


def _records_to_frame(records: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(records)


def _safe_analysis_records(
    name: str,
    callback: Any,
    columns: list[str],
) -> pd.DataFrame:
    try:
        return _records_to_frame(callback(), columns)
    except (ValueError, FileNotFoundError):
        LOGGER.warning("Action recommendation dependency unavailable: %s", name, exc_info=True)
        return pd.DataFrame(columns=columns)


def _priority_rank(priority: str) -> int:
    if priority == "High":
        return 1
    if priority == "Medium":
        return 2
    return 3


def _build_primary_downtime_frame(downtime: pd.DataFrame) -> pd.DataFrame:
    if downtime.empty:
        return pd.DataFrame(columns=["machine_id", "primary_downtime_reason", "primary_downtime_events"])

    return downtime.sort_values(
        by=["downtime_events", "machine_id", "downtime_reason"],
        ascending=[False, True, True],
    ).drop_duplicates(subset=["machine_id"]).rename(
        columns={
            "downtime_reason": "primary_downtime_reason",
            "downtime_events": "primary_downtime_events",
        }
    )[["machine_id", "primary_downtime_reason", "primary_downtime_events"]]


def build_machine_action_context() -> pd.DataFrame:
    utilization = _safe_analysis_records(
        "machine utilization",
        get_machine_utilization,
        [
            "machine_id",
            "machine_type",
            "location",
            "latest_order_id",
            "latest_order_status",
            "open_order_count",
            "running_order_count",
            "planned_order_count",
            "open_order_quantity",
            "stopped_events",
            "has_log_data",
            "utilization_pct",
        ],
    )
    bottlenecks = _safe_analysis_records(
        "bottleneck ranking",
        get_bottleneck_machines,
        [
            "machine_id",
            "latest_order_id",
            "open_order_count",
            "open_order_quantity",
            "downtime_events",
            "utilization_pct",
            "bottleneck_score",
            "bottleneck_reason",
        ],
    )
    downtime = _safe_analysis_records(
        "downtime summary",
        get_downtime_summary,
        ["machine_id", "downtime_reason", "downtime_events", "latest_order_id"],
    )

    if utilization.empty:
        return pd.DataFrame(
            columns=[
                "machine_id",
                "machine_type",
                "location",
                "latest_order_id",
                "latest_order_status",
                "open_order_count",
                "running_order_count",
                "planned_order_count",
                "open_order_quantity",
                "stopped_events",
                "has_log_data",
                "utilization_pct",
                "downtime_events",
                "bottleneck_score",
                "bottleneck_reason",
                "primary_downtime_reason",
                "primary_downtime_events",
            ]
        )

    primary_downtime = _build_primary_downtime_frame(downtime)
    machine_context = utilization.merge(
        bottlenecks[["machine_id", "downtime_events", "bottleneck_score", "bottleneck_reason"]],
        on="machine_id",
        how="left",
        suffixes=("", "_bottleneck"),
    ).merge(primary_downtime, on="machine_id", how="left")

    machine_context["downtime_events"] = machine_context["downtime_events"].fillna(0).astype(int)
    machine_context["stopped_events"] = machine_context["stopped_events"].fillna(0).astype(int)
    machine_context["open_order_count"] = machine_context["open_order_count"].fillna(0).astype(int)
    machine_context["running_order_count"] = machine_context["running_order_count"].fillna(0).astype(int)
    machine_context["planned_order_count"] = machine_context["planned_order_count"].fillna(0).astype(int)
    machine_context["open_order_quantity"] = machine_context["open_order_quantity"].fillna(0).astype(int)
    machine_context["utilization_pct"] = machine_context["utilization_pct"].fillna(0).round(2)
    machine_context["bottleneck_score"] = machine_context["bottleneck_score"].fillna(0).round(2)
    machine_context["bottleneck_reason"] = machine_context["bottleneck_reason"].fillna("No bottleneck signal")
    machine_context["primary_downtime_reason"] = machine_context["primary_downtime_reason"].fillna("Unknown")
    machine_context["primary_downtime_events"] = machine_context["primary_downtime_events"].fillna(0).astype(int)
    machine_context["latest_order_id"] = machine_context["latest_order_id"].fillna("None")
    machine_context["latest_order_status"] = machine_context["latest_order_status"].fillna("None")
    machine_context["has_log_data"] = machine_context["has_log_data"].fillna(False)
    return machine_context


def build_order_action_context(machine_context: pd.DataFrame) -> pd.DataFrame:
    schedule_risk = _safe_analysis_records(
        "schedule risk",
        get_schedule_risk_orders,
        [
            "order_id",
            "product_id",
            "machine_id",
            "status",
            "quantity",
            "is_late",
            "utilization_pct",
            "downtime_events",
            "bottleneck_score",
            "schedule_risk_score",
            "risk_level",
            "schedule_risk_reason",
        ],
    )
    if schedule_risk.empty:
        return pd.DataFrame(
            columns=[
                "order_id",
                "product_id",
                "machine_id",
                "status",
                "quantity",
                "is_late",
                "utilization_pct",
                "downtime_events",
                "bottleneck_score",
                "schedule_risk_score",
                "risk_level",
                "schedule_risk_reason",
                "machine_type",
                "location",
                "primary_downtime_reason",
                "latest_order_status",
            ]
        )

    order_context = schedule_risk.merge(
        machine_context[
            [
                "machine_id",
                "machine_type",
                "location",
                "primary_downtime_reason",
                "latest_order_status",
                "open_order_count",
            ]
        ],
        on="machine_id",
        how="left",
    )
    order_context["risk_level"] = order_context["risk_level"].fillna("Low")
    order_context["primary_downtime_reason"] = order_context["primary_downtime_reason"].fillna("Unknown")
    order_context["schedule_risk_reason"] = order_context["schedule_risk_reason"].fillna("No schedule risk evidence")
    order_context["schedule_risk_score"] = order_context["schedule_risk_score"].fillna(0).round(2)
    order_context["bottleneck_score"] = order_context["bottleneck_score"].fillna(0).round(2)
    order_context["utilization_pct"] = order_context["utilization_pct"].fillna(0).round(2)
    order_context["downtime_events"] = order_context["downtime_events"].fillna(0).astype(int)
    order_context["is_late"] = order_context["is_late"].fillna(False)
    return order_context


def _build_recommendation(
    *,
    entity_type: str,
    entity_id: str,
    issue: str,
    recommendation: str,
    priority: str,
    machine_id: str,
    order_id: str,
    source: str,
    evidence: str,
) -> dict[str, str]:
    return {
        "entity_type": entity_type,
        "entity_id": entity_id,
        "issue": issue,
        "recommendation": recommendation,
        "priority": priority,
        "machine_id": machine_id,
        "order_id": order_id,
        "source": source,
        "evidence": evidence,
    }


def recommend_move_order_to_alternate_machine(order_context: pd.DataFrame) -> list[dict[str, str]]:
    recommendations: list[dict[str, str]] = []
    if order_context.empty:
        return recommendations

    candidate_orders = order_context[
        (order_context["risk_level"] == "High")
        & (
            (order_context["bottleneck_score"] >= 8)
            | (order_context["utilization_pct"] <= 10)
            | (order_context["downtime_events"] >= 2)
        )
        & (order_context["status"] != "Completed")
    ]

    for row in candidate_orders.itertuples(index=False):
        recommendations.append(
            _build_recommendation(
                entity_type="order",
                entity_id=str(row.order_id),
                issue=(
                    f"Order {row.order_id} is at high schedule risk on machine {row.machine_id} "
                    f"with utilization at {row.utilization_pct:.2f}% and bottleneck score {row.bottleneck_score:.2f}."
                ),
                recommendation=(
                    f"Move order {row.order_id} to an alternate machine or capacity slot because "
                    f"machine {row.machine_id} is unlikely to recover the schedule on time."
                ),
                priority="High" if bool(row.is_late) else "Medium",
                machine_id=str(row.machine_id),
                order_id=str(row.order_id),
                source="schedule_risk+bottleneck",
                evidence=str(row.schedule_risk_reason),
            )
        )

    return recommendations


def recommend_expedite_material(
    machine_context: pd.DataFrame,
    order_context: pd.DataFrame,
) -> list[dict[str, str]]:
    recommendations: list[dict[str, str]] = []
    if machine_context.empty:
        return recommendations

    material_rows = machine_context[machine_context["primary_downtime_reason"] == "Material Shortage"]
    for row in material_rows.itertuples(index=False):
        impacted_orders = order_context[
            (order_context["machine_id"] == row.machine_id) & (order_context["status"] != "Completed")
        ].sort_values(by=["schedule_risk_score", "order_id"], ascending=[False, True])

        if impacted_orders.empty:
            recommendations.append(
                _build_recommendation(
                    entity_type="machine",
                    entity_id=str(row.machine_id),
                    issue=(
                        f"Machine {row.machine_id} has {row.primary_downtime_events} downtime event(s) tied to material shortage."
                    ),
                    recommendation=(
                        f"Expedite material to machine {row.machine_id} and confirm line-side availability before restarting production."
                    ),
                    priority="High",
                    machine_id=str(row.machine_id),
                    order_id=str(row.latest_order_id),
                    source="downtime",
                    evidence=str(row.bottleneck_reason),
                )
            )
            continue

        top_order = impacted_orders.iloc[0]
        recommendations.append(
            _build_recommendation(
                entity_type="order",
                entity_id=str(top_order["order_id"]),
                issue=(
                    f"Order {top_order['order_id']} is exposed to material shortage on machine {row.machine_id}."
                ),
                recommendation=(
                    f"Expedite material for order {top_order['order_id']} and stage it at machine {row.machine_id} before the next production window."
                ),
                priority="High",
                machine_id=str(row.machine_id),
                order_id=str(top_order["order_id"]),
                source="downtime+schedule_risk",
                evidence=str(top_order["schedule_risk_reason"]),
            )
        )

    return recommendations


def recommend_reschedule_overdue_orders(order_context: pd.DataFrame) -> list[dict[str, str]]:
    recommendations: list[dict[str, str]] = []
    if order_context.empty:
        return recommendations

    overdue_orders = order_context[(order_context["is_late"]) & (order_context["status"] != "Completed")]
    for row in overdue_orders.itertuples(index=False):
        recommendations.append(
            _build_recommendation(
                entity_type="order",
                entity_id=str(row.order_id),
                issue=(
                    f"Order {row.order_id} is overdue and remains in status {row.status} on machine {row.machine_id}."
                ),
                recommendation=(
                    f"Reschedule overdue order {row.order_id}, assign a new completion commitment, and notify the planner of the slip."
                ),
                priority="High",
                machine_id=str(row.machine_id),
                order_id=str(row.order_id),
                source="schedule_risk",
                evidence=str(row.schedule_risk_reason),
            )
        )

    return recommendations


def recommend_investigate_tool_change_delays(machine_context: pd.DataFrame) -> list[dict[str, str]]:
    recommendations: list[dict[str, str]] = []
    if machine_context.empty:
        return recommendations

    tool_change_rows = machine_context[
        (machine_context["primary_downtime_reason"] == "Tool Change")
        & (machine_context["downtime_events"] >= 1)
    ]
    for row in tool_change_rows.itertuples(index=False):
        priority = "High" if row.downtime_events >= 2 or row.bottleneck_score >= 8 else "Medium"
        recommendations.append(
            _build_recommendation(
                entity_type="machine",
                entity_id=str(row.machine_id),
                issue=(
                    f"Machine {row.machine_id} is losing productive time to tool change delays."
                ),
                recommendation=(
                    f"Investigate repeated tool change delays on machine {row.machine_id}, pre-stage tools, and review the setup sequence."
                ),
                priority=priority,
                machine_id=str(row.machine_id),
                order_id=str(row.latest_order_id),
                source="downtime",
                evidence=(
                    f"Primary downtime reason={row.primary_downtime_reason}, events={row.downtime_events}, "
                    f"utilization={row.utilization_pct:.2f}%"
                ),
            )
        )

    return recommendations


def recommend_schedule_maintenance(machine_context: pd.DataFrame) -> list[dict[str, str]]:
    recommendations: list[dict[str, str]] = []
    if machine_context.empty:
        return recommendations

    maintenance_rows = machine_context[
        (machine_context["utilization_pct"] < 40)
        & (machine_context["downtime_events"] >= 2)
        & (~machine_context["primary_downtime_reason"].isin(["Material Shortage", "Tool Change"]))
    ]
    for row in maintenance_rows.itertuples(index=False):
        priority = "High" if row.bottleneck_score >= 8 or row.utilization_pct == 0 else "Medium"
        recommendations.append(
            _build_recommendation(
                entity_type="machine",
                entity_id=str(row.machine_id),
                issue=(
                    f"Machine {row.machine_id} has sustained downtime and low utilization without a supply or setup explanation."
                ),
                recommendation=(
                    f"Schedule maintenance for machine {row.machine_id} and inspect the line for mechanical or controls-related faults."
                ),
                priority=priority,
                machine_id=str(row.machine_id),
                order_id=str(row.latest_order_id),
                source="utilization+downtime",
                evidence=(
                    f"Downtime events={row.downtime_events}, utilization={row.utilization_pct:.2f}%, "
                    f"reason={row.primary_downtime_reason}"
                ),
            )
        )

    return recommendations


def _deduplicate_recommendations(recommendations: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str, str]] = set()
    deduplicated: list[dict[str, str]] = []
    for recommendation in recommendations:
        key = (
            recommendation["entity_type"],
            recommendation["entity_id"],
            recommendation["recommendation"],
        )
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(recommendation)
    return deduplicated


def get_action_recommendation_frame() -> pd.DataFrame:
    LOGGER.info("Analysis started: action recommendations")
    try:
        machine_context = build_machine_action_context()
        order_context = build_order_action_context(machine_context)

        recommendations = [
            *recommend_move_order_to_alternate_machine(order_context),
            *recommend_expedite_material(machine_context, order_context),
            *recommend_reschedule_overdue_orders(order_context),
            *recommend_investigate_tool_change_delays(machine_context),
            *recommend_schedule_maintenance(machine_context),
        ]
        recommendations = _deduplicate_recommendations(recommendations)
        if not recommendations:
            result = pd.DataFrame(columns=OUTPUT_COLUMNS)
        else:
            result = pd.DataFrame(recommendations)
            result["priority_rank"] = result["priority"].map(_priority_rank)
            result = result.sort_values(
                by=["priority_rank", "entity_type", "entity_id", "recommendation"],
                ascending=[True, True, True, True],
            ).drop(columns=["priority_rank"])
            result = result[OUTPUT_COLUMNS]
    except Exception:
        LOGGER.exception("Analysis failed: action recommendations")
        raise
    LOGGER.info("Analysis completed: action recommendations (%s rows)", len(result.index))
    return result


def get_action_recommendations() -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], get_action_recommendation_frame().to_dict(orient="records"))


def get_action_recommendation_sample_output(recommendations: pd.DataFrame | None = None) -> str:
    result = get_action_recommendation_frame() if recommendations is None else recommendations
    if result.empty:
        return "No MES action recommendations available."
    return "MES Action Recommendations\n\n" + result.to_string(index=False)


def main() -> None:
    print(get_action_recommendation_sample_output())


if __name__ == "__main__":
    main()