from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data_loader.load_mes_data import load_mes_data, validate_columns
from src.tools.logging_utils import get_logger


REQUIRED_MACHINE_COLUMNS = ["machine_id", "machine_type", "capacity", "location"]
REQUIRED_ORDER_COLUMNS = ["order_id", "product_id", "quantity", "machine_id", "start_time", "end_time", "status"]
REQUIRED_LOG_COLUMNS = [
    "machine_id",
    "timestamp",
    "status",
    "downtime_reason",
    "cycle_time",
]
LOGGER = get_logger(__name__)


def _load_mes_context() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    LOGGER.info("Analysis started: load MES context")
    try:
        machines, production_orders, machine_logs = load_mes_data()
        validate_columns(machines, REQUIRED_MACHINE_COLUMNS, "machines.csv")
        validate_columns(production_orders, REQUIRED_ORDER_COLUMNS, "production_orders.csv")
        validate_columns(machine_logs, REQUIRED_LOG_COLUMNS, "machine_logs.csv")
    except Exception:
        LOGGER.exception("Failed while loading MES context for analysis")
        raise

    machines = machines.copy()
    machines["capacity"] = pd.to_numeric(machines["capacity"], errors="coerce").fillna(0).astype(int)

    orders = production_orders.copy()
    orders["status"] = orders["status"].fillna("Unknown")
    orders["quantity"] = pd.to_numeric(orders["quantity"], errors="coerce").fillna(0).astype(int)
    orders["start_time"] = pd.to_datetime(orders["start_time"], errors="coerce")
    orders["end_time"] = pd.to_datetime(orders["end_time"], errors="coerce")

    logs = machine_logs.copy()
    logs["status"] = logs["status"].fillna("Unknown")
    logs["downtime_reason"] = logs["downtime_reason"].fillna("Unknown")
    logs["cycle_time"] = pd.to_numeric(logs["cycle_time"], errors="coerce")
    LOGGER.info("Analysis completed: load MES context")
    return machines, orders, logs


def _build_order_summary(orders: pd.DataFrame) -> pd.DataFrame:
    if orders.empty:
        return pd.DataFrame(
            columns=[
                "machine_id",
                "order_count",
                "open_order_count",
                "running_order_count",
                "planned_order_count",
                "completed_order_count",
                "total_order_quantity",
                "open_order_quantity",
                "latest_order_id",
                "latest_order_status",
            ]
        )

    order_summary_input = orders.copy()
    order_summary_input["is_running_order"] = (order_summary_input["status"] == "Running").astype(int)
    order_summary_input["is_planned_order"] = (order_summary_input["status"] == "Planned").astype(int)
    order_summary_input["is_completed_order"] = (order_summary_input["status"] == "Completed").astype(int)
    order_summary_input["open_order_quantity"] = order_summary_input["quantity"].where(
        order_summary_input["status"].isin(["Running", "Planned"]),
        0,
    )

    order_summary = (
        order_summary_input.groupby("machine_id")
        .agg(
            order_count=("order_id", "count"),
            running_order_count=("is_running_order", "sum"),
            planned_order_count=("is_planned_order", "sum"),
            completed_order_count=("is_completed_order", "sum"),
            total_order_quantity=("quantity", "sum"),
            open_order_quantity=("open_order_quantity", "sum"),
        )
        .reset_index()
    )
    order_summary["open_order_count"] = (
        order_summary["running_order_count"] + order_summary["planned_order_count"]
    )

    latest_orders = (
        orders.sort_values(by=["machine_id", "start_time", "end_time", "order_id"])
        .groupby("machine_id", as_index=False)
        .tail(1)[["machine_id", "order_id", "status"]]
        .rename(columns={"order_id": "latest_order_id", "status": "latest_order_status"})
    )
    return order_summary.merge(latest_orders, on="machine_id", how="left")


def _build_machine_context(machines: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    order_summary = _build_order_summary(orders)
    machine_context = machines.merge(order_summary, on="machine_id", how="left")
    numeric_columns = [
        "order_count",
        "open_order_count",
        "running_order_count",
        "planned_order_count",
        "completed_order_count",
        "total_order_quantity",
        "open_order_quantity",
    ]
    for column in numeric_columns:
        machine_context[column] = machine_context[column].fillna(0).astype(int)
    machine_context["latest_order_id"] = machine_context["latest_order_id"].fillna("None")
    machine_context["latest_order_status"] = machine_context["latest_order_status"].fillna("None")
    return machine_context


def _build_bottleneck_reason(row: pd.Series) -> str:
    reasons: list[str] = []
    if int(row["downtime_events"]) > 0:
        reasons.append(f"{int(row['downtime_events'])} downtime event(s)")
    if int(row["open_order_count"]) > 0:
        reasons.append(f"{int(row['open_order_count'])} open order(s)")
    if float(row["utilization_pct"]) < 50 and bool(row["has_log_data"]):
        reasons.append(f"{float(row['utilization_pct']):.2f}% utilization")
    if float(row["avg_cycle_time"]) > 0:
        reasons.append(f"{float(row['avg_cycle_time']):.2f}s average cycle time")
    if not reasons:
        reasons.append("no active production pressure detected")
    return ", ".join(reasons)


def _build_schedule_risk_reason(row: pd.Series) -> str:
    reasons: list[str] = []
    if bool(row["is_late"]):
        reasons.append("order end time has passed")
    if int(row["downtime_events"]) > 0:
        reasons.append(f"{int(row['downtime_events'])} machine downtime event(s)")
    if float(row["utilization_pct"]) <= 0 and bool(row["has_log_data"]):
        reasons.append("machine is currently not running")
    elif float(row["utilization_pct"]) < 50 and bool(row["has_log_data"]):
        reasons.append(f"utilization is only {float(row['utilization_pct']):.2f}%")
    if not bool(row["has_log_data"]):
        reasons.append("no recent log activity for this machine")
    if row["status"] == "Planned":
        reasons.append("order has not started")
    if row["status"] == "Running":
        reasons.append("order is still in progress")
    if not reasons:
        reasons.append("schedule appears stable")
    return ", ".join(reasons)


def get_machine_utilization() -> list[dict[str, Any]]:
    LOGGER.info("Analysis started: machine utilization")
    try:
        machines, orders, logs = _load_mes_context()
        machine_context = _build_machine_context(machines, orders)
        status_counts = logs.groupby(["machine_id", "status"]).size().unstack(fill_value=0)
        status_counts["total_events"] = status_counts.sum(axis=1)
        running_events = status_counts.get("Running", pd.Series(0, index=status_counts.index))
        stopped_events = status_counts.get("Stopped", pd.Series(0, index=status_counts.index))
        status_counts["running_events"] = running_events.astype(int)
        status_counts["stopped_events"] = stopped_events.astype(int)
        status_counts["utilization_pct"] = (
            status_counts["running_events"] / status_counts["total_events"].where(status_counts["total_events"] > 0, 1)
        ) * 100

        report = (
            machine_context.merge(
                status_counts[["running_events", "stopped_events", "total_events", "utilization_pct"]].reset_index(),
                on="machine_id",
                how="left",
            )
            .reset_index()
            .sort_values(by=["open_order_count", "utilization_pct", "machine_id"], ascending=[False, True, True])
        )
        for column in ["running_events", "stopped_events", "total_events"]:
            report[column] = report[column].fillna(0).astype(int)
        report["utilization_pct"] = report["utilization_pct"].fillna(0).round(2)
        report["has_log_data"] = report["total_events"] > 0
        report = report[
            [
                "machine_id",
                "machine_type",
                "location",
                "capacity",
                "latest_order_id",
                "latest_order_status",
                "order_count",
                "open_order_count",
                "running_order_count",
                "planned_order_count",
                "completed_order_count",
                "total_order_quantity",
                "open_order_quantity",
                "running_events",
                "stopped_events",
                "total_events",
                "has_log_data",
                "utilization_pct",
            ]
        ]
        result = cast(list[dict[str, Any]], report.to_dict(orient="records"))
    except Exception:
        LOGGER.exception("Analysis failed: machine utilization")
        raise
    LOGGER.info("Analysis completed: machine utilization (%s rows)", len(result))
    return result


def get_downtime_summary() -> list[dict[str, Any]]:
    LOGGER.info("Analysis started: downtime summary")
    try:
        machines, orders, logs = _load_mes_context()
        machine_context = _build_machine_context(machines, orders)
        downtime_logs = logs[logs["status"].str.lower() == "stopped"].copy()
        if downtime_logs.empty:
            LOGGER.info("Analysis completed: downtime summary (0 rows)")
            return []

        summary = (
            downtime_logs.groupby(["machine_id", "downtime_reason"])
            .size()
            .reset_index(name="downtime_events")
            .merge(machine_context, on="machine_id", how="left")
            .sort_values(by=["downtime_events", "machine_id"], ascending=[False, True])
        )
        summary = summary[
            [
                "machine_id",
                "machine_type",
                "location",
                "capacity",
                "downtime_reason",
                "downtime_events",
                "latest_order_id",
                "latest_order_status",
                "open_order_count",
                "open_order_quantity",
            ]
        ]
        result = cast(list[dict[str, Any]], summary.to_dict(orient="records"))
    except Exception:
        LOGGER.exception("Analysis failed: downtime summary")
        raise
    LOGGER.info("Analysis completed: downtime summary (%s rows)", len(result))
    return result


def get_bottleneck_machines() -> list[dict[str, Any]]:
    LOGGER.info("Analysis started: bottleneck ranking")
    try:
        _, _, logs = _load_mes_context()
        utilization = pd.DataFrame(get_machine_utilization())
        downtime = pd.DataFrame(get_downtime_summary())

        average_cycle_time = logs.groupby("machine_id").agg(avg_cycle_time=("cycle_time", "mean")).reset_index()
        average_cycle_time["avg_cycle_time"] = average_cycle_time["avg_cycle_time"].round(2)

        if downtime.empty:
            downtime_counts = pd.DataFrame(
                {
                    "machine_id": utilization["machine_id"],
                    "downtime_events": 0,
                }
            )
        else:
            downtime_counts = (
                downtime.groupby("machine_id").agg(downtime_events=("downtime_events", "sum")).reset_index()
                .sort_values(by=["downtime_events", "machine_id"], ascending=[False, True])
            )

        bottlenecks = utilization.merge(downtime_counts, on="machine_id", how="left").merge(
            average_cycle_time, on="machine_id", how="left"
        )
        bottlenecks["downtime_events"] = bottlenecks["downtime_events"].fillna(0).astype(int)
        bottlenecks["avg_cycle_time"] = bottlenecks["avg_cycle_time"].fillna(0).round(2)
        bottlenecks["bottleneck_score"] = (
            (bottlenecks["downtime_events"] * 4)
            + (bottlenecks["planned_order_count"] * 3)
            + (bottlenecks["running_order_count"] * 2)
            + (bottlenecks["open_order_quantity"] / bottlenecks["capacity"].replace(0, 1))
            + ((100 - bottlenecks["utilization_pct"]) / 20)
            + (bottlenecks["avg_cycle_time"] / 60)
        ).round(2)
        no_pressure_mask = (~bottlenecks["has_log_data"]) & (bottlenecks["open_order_count"] == 0)
        bottlenecks.loc[no_pressure_mask, "bottleneck_score"] = 0
        bottlenecks["bottleneck_reason"] = bottlenecks.apply(_build_bottleneck_reason, axis=1)
        bottlenecks = bottlenecks.sort_values(
            by=["bottleneck_score", "downtime_events", "utilization_pct", "avg_cycle_time", "machine_id"],
            ascending=[False, False, True, False, True],
        )
        bottlenecks = bottlenecks[
            [
                "machine_id",
                "machine_type",
                "location",
                "capacity",
                "latest_order_id",
                "latest_order_status",
                "open_order_count",
                "open_order_quantity",
                "downtime_events",
                "utilization_pct",
                "avg_cycle_time",
                "bottleneck_score",
                "bottleneck_reason",
            ]
        ]
        result = cast(list[dict[str, Any]], bottlenecks.to_dict(orient="records"))
    except Exception:
        LOGGER.exception("Analysis failed: bottleneck ranking")
        raise
    LOGGER.info("Analysis completed: bottleneck ranking (%s rows)", len(result))
    return result


def get_schedule_risk_orders() -> list[dict[str, Any]]:
    LOGGER.info("Analysis started: schedule risk orders")
    try:
        machines, orders, _ = _load_mes_context()
        if orders.empty:
            LOGGER.info("Analysis completed: schedule risk orders (0 rows)")
            return []

        machine_context = _build_machine_context(machines, orders)
        utilization = pd.DataFrame(get_machine_utilization())
        bottlenecks = pd.DataFrame(get_bottleneck_machines())
        downtime_summary = pd.DataFrame(get_downtime_summary())

        if downtime_summary.empty:
            downtime_counts = pd.DataFrame(columns=["machine_id", "downtime_events"])
        else:
            downtime_counts = downtime_summary.groupby("machine_id", as_index=False).agg(
                downtime_events=("downtime_events", "sum")
            )

        risk_orders = orders.merge(
            machine_context[
                [
                    "machine_id",
                    "machine_type",
                    "location",
                    "capacity",
                    "open_order_count",
                    "open_order_quantity",
                ]
            ],
            on="machine_id",
            how="left",
        ).merge(
            utilization[["machine_id", "utilization_pct", "has_log_data"]],
            on="machine_id",
            how="left",
        ).merge(
            downtime_counts,
            on="machine_id",
            how="left",
        ).merge(
            bottlenecks[["machine_id", "bottleneck_score"]],
            on="machine_id",
            how="left",
        )
        now = pd.Timestamp.now().tz_localize(None)
        risk_orders["is_late"] = (risk_orders["status"] != "Completed") & (risk_orders["end_time"] < now)
        risk_orders["has_log_data"] = risk_orders["has_log_data"].fillna(False)
        risk_orders["utilization_pct"] = risk_orders["utilization_pct"].fillna(0).round(2)
        risk_orders["downtime_events"] = risk_orders["downtime_events"].fillna(0).astype(int)
        risk_orders["bottleneck_score"] = risk_orders["bottleneck_score"].fillna(0).round(2)
        risk_orders["schedule_risk_score"] = (
            risk_orders["is_late"].astype(int) * 6
            + (risk_orders["status"] == "Planned").astype(int) * 2
            + (risk_orders["status"] == "Running").astype(int)
            + risk_orders["downtime_events"] * 2
            + ((100 - risk_orders["utilization_pct"]) / 25)
            + (risk_orders["bottleneck_score"] / 5)
            + (~risk_orders["has_log_data"]).astype(int)
        ).round(2)
        completed_mask = risk_orders["status"] == "Completed"
        risk_orders.loc[completed_mask, "schedule_risk_score"] = 0
        risk_orders["risk_level"] = pd.cut(
            risk_orders["schedule_risk_score"],
            bins=[-1, 2.99, 6.99, 999],
            labels=["Low", "Medium", "High"],
        ).astype(str)
        risk_orders["schedule_risk_reason"] = risk_orders.apply(_build_schedule_risk_reason, axis=1)
        risk_orders = risk_orders.sort_values(
            by=["schedule_risk_score", "is_late", "order_id"],
            ascending=[False, False, True],
        )
        risk_orders["start_time"] = risk_orders["start_time"].dt.strftime("%Y-%m-%d %H:%M").fillna("Unknown")
        risk_orders["end_time"] = risk_orders["end_time"].dt.strftime("%Y-%m-%d %H:%M").fillna("Unknown")
        risk_orders = risk_orders[
            [
                "order_id",
                "product_id",
                "machine_id",
                "machine_type",
                "location",
                "status",
                "quantity",
                "start_time",
                "end_time",
                "is_late",
                "open_order_count",
                "open_order_quantity",
                "utilization_pct",
                "downtime_events",
                "bottleneck_score",
                "schedule_risk_score",
                "risk_level",
                "schedule_risk_reason",
            ]
        ]
        result = cast(list[dict[str, Any]], risk_orders.to_dict(orient="records"))
    except Exception:
        LOGGER.exception("Analysis failed: schedule risk orders")
        raise
    LOGGER.info("Analysis completed: schedule risk orders (%s rows)", len(result))
    return result


def main() -> None:
    print("\nMachine Utilization Report\n")
    print(pd.DataFrame(get_machine_utilization()).to_string(index=False))

    print("\nDowntime Summary\n")
    downtime_summary = get_downtime_summary()
    if downtime_summary:
        print(pd.DataFrame(downtime_summary).to_string(index=False))
    else:
        print("No downtime events found.")

    print("\nBottleneck Machines\n")
    print(pd.DataFrame(get_bottleneck_machines()).to_string(index=False))

    print("\nSchedule Risk Orders\n")
    print(pd.DataFrame(get_schedule_risk_orders()).to_string(index=False))


if __name__ == "__main__":
    main()
