from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data_loader.load_mes_data import load_mes_data
from src.tools.logging_utils import get_logger


MACHINE_DEFAULTS: dict[str, Any] = {
    "machine_id": "Unknown",
    "machine_type": "Unknown",
    "capacity": 0,
    "location": "Unknown",
}

ORDER_DEFAULTS: dict[str, Any] = {
    "order_id": "Unknown",
    "product_id": "Unknown",
    "quantity": 0,
    "machine_id": "Unknown",
    "start_time": pd.NaT,
    "end_time": pd.NaT,
    "status": "Unknown",
}

LOG_DEFAULTS: dict[str, Any] = {
    "machine_id": "Unknown",
    "timestamp": "Unknown",
    "status": "Unknown",
    "downtime_reason": "Unknown",
    "cycle_time": pd.NA,
}
LOGGER = get_logger(__name__)


def _ensure_columns(df: pd.DataFrame, defaults: dict[str, Any]) -> pd.DataFrame:
    safe_df = df.copy()
    for column, default in defaults.items():
        if column not in safe_df.columns:
            safe_df[column] = default
    return safe_df


def _normalize_machines(machines: pd.DataFrame) -> pd.DataFrame:
    safe_machines = _ensure_columns(machines, MACHINE_DEFAULTS)
    safe_machines["machine_id"] = safe_machines["machine_id"].fillna("Unknown").astype(str)
    safe_machines["machine_type"] = safe_machines["machine_type"].fillna("Unknown").astype(str)
    safe_machines["location"] = safe_machines["location"].fillna("Unknown").astype(str)
    safe_machines["capacity"] = pd.to_numeric(safe_machines["capacity"], errors="coerce").fillna(0).astype(int)
    return safe_machines[["machine_id", "machine_type", "capacity", "location"]]


def _normalize_orders(orders: pd.DataFrame) -> pd.DataFrame:
    safe_orders = _ensure_columns(orders, ORDER_DEFAULTS)
    for column in ["order_id", "product_id", "machine_id", "status"]:
        safe_orders[column] = safe_orders[column].fillna("Unknown").astype(str)
    safe_orders["quantity"] = pd.to_numeric(safe_orders["quantity"], errors="coerce").fillna(0).astype(int)
    safe_orders["start_time"] = pd.to_datetime(safe_orders["start_time"], errors="coerce")
    safe_orders["end_time"] = pd.to_datetime(safe_orders["end_time"], errors="coerce")
    return safe_orders[["order_id", "product_id", "quantity", "machine_id", "start_time", "end_time", "status"]]


def _normalize_logs(logs: pd.DataFrame) -> pd.DataFrame:
    safe_logs = _ensure_columns(logs, LOG_DEFAULTS)
    for column in ["machine_id", "timestamp", "status", "downtime_reason"]:
        safe_logs[column] = safe_logs[column].fillna("Unknown").astype(str)
    safe_logs["cycle_time"] = pd.to_numeric(safe_logs["cycle_time"], errors="coerce")
    return safe_logs[["machine_id", "timestamp", "status", "downtime_reason", "cycle_time"]]


def load_root_cause_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    LOGGER.info("Analysis started: root cause input normalization")
    try:
        machines, production_orders, machine_logs = load_mes_data()
        result = (
            _normalize_machines(machines),
            _normalize_orders(production_orders),
            _normalize_logs(machine_logs),
        )
    except Exception:
        LOGGER.exception("Failed while preparing root cause inputs")
        raise
    LOGGER.info("Analysis completed: root cause input normalization")
    return result


def build_machine_signal_frame(
    machines: pd.DataFrame,
    production_orders: pd.DataFrame,
    machine_logs: pd.DataFrame,
) -> pd.DataFrame:
    status_counts = machine_logs.groupby(["machine_id", "status"]).size().unstack(fill_value=0)
    status_counts["total_events"] = status_counts.sum(axis=1)
    running_events = status_counts.get("Running", pd.Series(0, index=status_counts.index))
    stopped_events = status_counts.get("Stopped", pd.Series(0, index=status_counts.index))
    status_counts["running_events"] = running_events.astype(int)
    status_counts["stopped_events"] = stopped_events.astype(int)
    status_counts["utilization_pct"] = (
        status_counts["running_events"] / status_counts["total_events"].where(status_counts["total_events"] > 0, 1)
    ) * 100

    order_summary = (
        production_orders.assign(
            open_order_count=production_orders["status"].isin(["Running", "Planned"]).astype(int)
        )
        .groupby("machine_id", as_index=False)
        .agg(
            order_count=("order_id", "count"),
            open_order_count=("open_order_count", "sum"),
        )
    )

    downtime_summary = (
        machine_logs[machine_logs["status"].str.lower() == "stopped"]
        .groupby(["machine_id", "downtime_reason"], as_index=False)
        .size()
        .rename(columns={"size": "downtime_events"})
    )
    primary_downtime = pd.DataFrame(columns=["machine_id", "primary_downtime_reason", "downtime_events"])
    if not downtime_summary.empty:
        primary_downtime = downtime_summary.sort_values(
            by=["downtime_events", "machine_id", "downtime_reason"],
            ascending=[False, True, True],
        ).drop_duplicates(subset=["machine_id"]).rename(
            columns={"downtime_reason": "primary_downtime_reason"}
        )

    machine_signals = machines.merge(status_counts.reset_index(), on="machine_id", how="left")
    machine_signals = machine_signals.merge(order_summary, on="machine_id", how="left")
    machine_signals = machine_signals.merge(primary_downtime, on="machine_id", how="left")

    for column in ["total_events", "running_events", "stopped_events", "order_count", "open_order_count", "downtime_events"]:
        if column in machine_signals.columns:
            machine_signals[column] = machine_signals[column].fillna(0).astype(int)
    utilization_series = machine_signals["utilization_pct"] if "utilization_pct" in machine_signals.columns else pd.Series(0, index=machine_signals.index)
    machine_signals["utilization_pct"] = utilization_series.fillna(0).round(2)
    machine_signals["primary_downtime_reason"] = machine_signals["primary_downtime_reason"].fillna("Unknown")
    machine_signals["repeated_stoppages"] = machine_signals["stopped_events"] >= 2
    machine_signals["low_utilization"] = machine_signals["utilization_pct"] < 50
    machine_signals["high_bottleneck_risk"] = (
        (machine_signals["utilization_pct"] == 0) & (machine_signals["stopped_events"] > 0)
    )
    return machine_signals[
        [
            "machine_id",
            "machine_type",
            "location",
            "capacity",
            "order_count",
            "open_order_count",
            "running_events",
            "stopped_events",
            "total_events",
            "utilization_pct",
            "downtime_events",
            "primary_downtime_reason",
            "repeated_stoppages",
            "low_utilization",
            "high_bottleneck_risk",
        ]
    ]


def build_order_risk_frame(production_orders: pd.DataFrame, machine_signals: pd.DataFrame) -> pd.DataFrame:
    now = pd.Timestamp.now().tz_localize(None)
    order_risk = production_orders.copy()
    order_risk["is_delayed"] = (
        order_risk["end_time"].notna()
        & (order_risk["end_time"] < now)
        & (order_risk["status"].str.lower() != "completed")
    )
    order_risk = order_risk.merge(
        machine_signals[
            [
                "machine_id",
                "utilization_pct",
                "stopped_events",
                "downtime_events",
                "primary_downtime_reason",
                "high_bottleneck_risk",
            ]
        ],
        on="machine_id",
        how="left",
    )
    order_risk["utilization_pct"] = order_risk["utilization_pct"].fillna(0).round(2)
    order_risk["stopped_events"] = order_risk["stopped_events"].fillna(0).astype(int)
    order_risk["downtime_events"] = order_risk["downtime_events"].fillna(0).astype(int)
    order_risk["primary_downtime_reason"] = order_risk["primary_downtime_reason"].fillna("Unknown")
    high_bottleneck_series = order_risk["high_bottleneck_risk"] if "high_bottleneck_risk" in order_risk.columns else pd.Series(False, index=order_risk.index)
    order_risk["high_bottleneck_risk"] = high_bottleneck_series.astype("boolean").fillna(False).astype(bool)
    return order_risk


def detect_machine_root_causes(machine_signals: pd.DataFrame) -> pd.DataFrame:
    findings: list[dict[str, Any]] = []

    for row in machine_signals.itertuples(index=False):
        if row.low_utilization:
            findings.append(
                {
                    "scope": "Machine",
                    "machine_id": row.machine_id,
                    "order_id": "None",
                    "root_cause_type": "Low Machine Utilization",
                    "severity": "High" if row.utilization_pct == 0 else "Medium",
                    "bottleneck_risk": "High" if row.high_bottleneck_risk else "Medium",
                    "summary": f"Machine {row.machine_id} is running at {row.utilization_pct:.2f}% utilization.",
                    "evidence": f"Running events={row.running_events}, stopped events={row.stopped_events}.",
                }
            )
        if row.repeated_stoppages:
            findings.append(
                {
                    "scope": "Machine",
                    "machine_id": row.machine_id,
                    "order_id": "None",
                    "root_cause_type": "Repeated Stoppages",
                    "severity": "High",
                    "bottleneck_risk": "High" if row.high_bottleneck_risk else "Medium",
                    "summary": f"Machine {row.machine_id} has repeated stoppages.",
                    "evidence": f"Stopped events={row.stopped_events}, downtime reason={row.primary_downtime_reason}.",
                }
            )
        if row.primary_downtime_reason == "Material Shortage":
            findings.append(
                {
                    "scope": "Machine",
                    "machine_id": row.machine_id,
                    "order_id": "None",
                    "root_cause_type": "Material Shortage",
                    "severity": "High",
                    "bottleneck_risk": "High" if row.high_bottleneck_risk else "Medium",
                    "summary": f"Machine {row.machine_id} is constrained by material shortage.",
                    "evidence": f"Downtime events={row.downtime_events}, utilization={row.utilization_pct:.2f}%.",
                }
            )
        if row.primary_downtime_reason == "Tool Change":
            findings.append(
                {
                    "scope": "Machine",
                    "machine_id": row.machine_id,
                    "order_id": "None",
                    "root_cause_type": "Tool Change Delay",
                    "severity": "Medium",
                    "bottleneck_risk": "High" if row.high_bottleneck_risk else "Medium",
                    "summary": f"Machine {row.machine_id} is losing time to tool change delays.",
                    "evidence": f"Downtime events={row.downtime_events}, stopped events={row.stopped_events}.",
                }
            )
        if row.high_bottleneck_risk:
            findings.append(
                {
                    "scope": "Machine",
                    "machine_id": row.machine_id,
                    "order_id": "None",
                    "root_cause_type": "High Bottleneck Risk",
                    "severity": "High",
                    "bottleneck_risk": "High",
                    "summary": f"Machine {row.machine_id} has 0% utilization with stopped events and should be treated as a bottleneck.",
                    "evidence": f"Utilization={row.utilization_pct:.2f}%, stopped events={row.stopped_events}.",
                }
            )

    if not findings:
        return pd.DataFrame(
            columns=["scope", "machine_id", "order_id", "root_cause_type", "severity", "bottleneck_risk", "summary", "evidence"]
        )
    return pd.DataFrame(findings)


def detect_order_delay_root_causes(order_risk: pd.DataFrame) -> pd.DataFrame:
    findings: list[dict[str, Any]] = []

    delayed_orders = order_risk[order_risk["is_delayed"]].copy()
    for row in delayed_orders.itertuples(index=False):
        linked_reason = row.primary_downtime_reason if row.primary_downtime_reason != "Unknown" else "No linked downtime reason"
        findings.append(
            {
                "scope": "Order",
                "machine_id": row.machine_id,
                "order_id": row.order_id,
                "root_cause_type": "Order Delay Risk",
                "severity": "High",
                "bottleneck_risk": "High" if bool(row.high_bottleneck_risk) else "Medium",
                "summary": f"Order {row.order_id} is delayed because its planned end time has passed and it is not completed.",
                "evidence": (
                    f"Status={row.status}, due={row.end_time}, downtime reason={linked_reason}, "
                    f"stopped events={row.stopped_events}."
                ),
            }
        )

    if not findings:
        return pd.DataFrame(
            columns=["scope", "machine_id", "order_id", "root_cause_type", "severity", "bottleneck_risk", "summary", "evidence"]
        )
    return pd.DataFrame(findings)


def get_root_cause_analysis() -> pd.DataFrame:
    LOGGER.info("Analysis started: root cause analysis")
    try:
        machines, production_orders, machine_logs = load_root_cause_inputs()
        machine_signals = build_machine_signal_frame(machines, production_orders, machine_logs)
        order_risk = build_order_risk_frame(production_orders, machine_signals)
        machine_findings = detect_machine_root_causes(machine_signals)
        order_findings = detect_order_delay_root_causes(order_risk)

        if machine_findings.empty and order_findings.empty:
            result = pd.DataFrame(
                columns=["scope", "machine_id", "order_id", "root_cause_type", "severity", "bottleneck_risk", "summary", "evidence"]
            )
        else:
            result = pd.concat([machine_findings, order_findings], ignore_index=True).sort_values(
                by=["severity", "scope", "machine_id", "order_id"],
                ascending=[True, True, True, True],
            )
    except Exception:
        LOGGER.exception("Analysis failed: root cause analysis")
        raise
    LOGGER.info("Analysis completed: root cause analysis (%s rows)", len(result.index))
    return result


def get_root_cause_summary(root_causes: pd.DataFrame | None = None) -> str:
    analysis_df = get_root_cause_analysis() if root_causes is None else root_causes
    if analysis_df.empty:
        return "No critical MES root causes were detected in the current dataset."

    summary_lines = ["MES Root Cause Summary", "======================"]
    for row in analysis_df.itertuples(index=False):
        identifier = f"machine {row.machine_id}" if row.scope == "Machine" else f"order {row.order_id} on machine {row.machine_id}"
        summary_lines.append(f"- {row.root_cause_type} [{row.severity}] for {identifier}: {row.summary}")
        summary_lines.append(f"  Evidence: {row.evidence}")
    return "\n".join(summary_lines)


def run_root_cause_analysis() -> tuple[pd.DataFrame, str]:
    LOGGER.info("Analysis started: root cause summary")
    try:
        root_causes = get_root_cause_analysis()
        summary = get_root_cause_summary(root_causes)
    except Exception:
        LOGGER.exception("Analysis failed: root cause summary")
        raise
    LOGGER.info("Analysis completed: root cause summary")
    return root_causes, summary


def main() -> None:
    root_causes, summary = run_root_cause_analysis()
    print(summary)
    print()
    if root_causes.empty:
        print("No root-cause rows to display.")
        return
    print(root_causes.to_string(index=False))


if __name__ == "__main__":
    main()