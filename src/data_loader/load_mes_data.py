from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd

from src.tools.logging_utils import get_logger


BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"
_MES_DATA_OVERRIDE: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None
LOGGER = get_logger(__name__)


def load_csv(filename: str) -> pd.DataFrame:
    file_path = RAW_DIR / filename
    if not file_path.exists():
        LOGGER.error("File not found during MES load: %s", file_path)
        raise FileNotFoundError(f"File not found: {file_path}")
    LOGGER.info("Loading MES file: %s", file_path)
    try:
        dataframe = pd.read_csv(file_path)
    except Exception:
        LOGGER.exception("Failed to load MES file: %s", file_path)
        raise
    LOGGER.info("Loaded MES file: %s (%s rows)", file_path.name, len(dataframe.index))
    return dataframe


def load_mes_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if _MES_DATA_OVERRIDE is not None:
        machines, production_orders, machine_logs = _MES_DATA_OVERRIDE
        LOGGER.info("Using MES data override for machines, production orders, and machine logs")
        return machines.copy(), production_orders.copy(), machine_logs.copy()
    LOGGER.info("Loading MES raw datasets from default data/raw directory")
    try:
        machines = load_csv("machines.csv")
        production_orders = load_csv("production_orders.csv")
        machine_logs = load_csv("machine_logs.csv")
    except Exception:
        LOGGER.exception("Failed to load MES raw datasets")
        raise
    return machines, production_orders, machine_logs


def set_mes_data_override(
    machines: pd.DataFrame,
    production_orders: pd.DataFrame,
    machine_logs: pd.DataFrame,
) -> None:
    global _MES_DATA_OVERRIDE
    _MES_DATA_OVERRIDE = (machines.copy(), production_orders.copy(), machine_logs.copy())
    LOGGER.info(
        "MES data override set: machines=%s orders=%s logs=%s",
        len(machines.index),
        len(production_orders.index),
        len(machine_logs.index),
    )


def clear_mes_data_override() -> None:
    global _MES_DATA_OVERRIDE
    _MES_DATA_OVERRIDE = None
    LOGGER.info("MES data override cleared")


@contextmanager
def use_mes_data_override(
    machines: pd.DataFrame,
    production_orders: pd.DataFrame,
    machine_logs: pd.DataFrame,
) -> Iterator[None]:
    global _MES_DATA_OVERRIDE
    previous_override = _MES_DATA_OVERRIDE
    set_mes_data_override(machines, production_orders, machine_logs)
    try:
        yield
    finally:
        _MES_DATA_OVERRIDE = previous_override


def validate_columns(df: pd.DataFrame, required_columns: list[str], name: str) -> None:
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        LOGGER.error("Column validation failed for %s. Missing columns: %s", name, missing)
        raise ValueError(f"{name} is missing columns: {missing}")
    LOGGER.info("Columns validated for %s", name)


def main() -> None:
    machines, production_orders, machine_logs = load_mes_data()

    validate_columns(
        machines,
        ["machine_id", "machine_type", "capacity", "location"],
        "machines.csv",
    )
    validate_columns(
        production_orders,
        ["order_id", "product_id", "quantity", "machine_id", "start_time", "end_time", "status"],
        "production_orders.csv",
    )
    validate_columns(
        machine_logs,
        ["machine_id", "timestamp", "status", "downtime_reason", "cycle_time"],
        "machine_logs.csv",
    )

    print("\nMachines:")
    print(machines.head())

    print("\nProduction Orders:")
    print(production_orders.head())

    print("\nMachine Logs:")
    print(machine_logs.head())

    print("\nMES data loaded successfully.")


if __name__ == "__main__":
    main()