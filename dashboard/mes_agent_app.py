from __future__ import annotations

import html
import io
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.agents.mes_agent import AVAILABLE_MODELS, ask_mes_agent_detailed
from src.analysis.action_recommendations import get_action_recommendation_frame
from src.analysis.confidence_score import get_confidence_score
from src.analysis.decision_support import get_root_cause_recommendations
from src.analysis.machine_utilization import (
    get_bottleneck_machines,
    get_downtime_summary,
    get_machine_utilization,
    get_schedule_risk_orders,
)
from src.analysis.root_cause_analysis import run_root_cause_analysis
from src.data_loader.load_mes_data import load_mes_data, use_mes_data_override, validate_columns
from src.tools.logging_utils import get_logger


st.set_page_config(page_title="MES Agent", page_icon="🏭", layout="wide")

REQUIRED_MACHINE_COLUMNS = ["machine_id", "machine_type", "capacity", "location"]
REQUIRED_ORDER_COLUMNS = ["order_id", "product_id", "quantity", "machine_id", "start_time", "end_time", "status"]
REQUIRED_LOG_COLUMNS = ["machine_id", "timestamp", "status", "downtime_reason", "cycle_time"]

UPLOAD_SPECS: dict[str, dict[str, Any]] = {
    "machines_upload": {
        "label": "machines",
        "display_name": "machines data",
        "required_columns": REQUIRED_MACHINE_COLUMNS,
        "file_name": "machines.csv or machines.xlsx",
    },
    "orders_upload": {
        "label": "production_orders",
        "display_name": "production orders data",
        "required_columns": REQUIRED_ORDER_COLUMNS,
        "file_name": "production_orders.csv or production_orders.xlsx",
    },
    "logs_upload": {
        "label": "machine_logs",
        "display_name": "machine logs data",
        "required_columns": REQUIRED_LOG_COLUMNS,
        "file_name": "machine_logs.csv or machine_logs.xlsx",
    },
}
LOGGER = get_logger(__name__)
TREND_GRANULARITY_OPTIONS = ["Hourly", "Daily"]
SNAPSHOT_CHART_TYPES = ["Bar", "Line", "Pie"]
TREND_CHART_TYPES = ["Line", "Area", "Bar"]

def _get_theme_tokens(theme_mode: str) -> dict[str, str]:
    if theme_mode == "Dark":
        return {
            "mes_ink": "#edf4f5",
            "mes_ink_soft": "#b2c4c8",
            "mes_paper": "#18262c",
            "mes_panel": "#1d2e35",
            "mes_panel_strong": "#243841",
            "mes_line": "rgba(222, 234, 236, 0.12)",
            "mes_shadow": "rgba(3, 10, 14, 0.35)",
            "mes_accent": "#7ec3d2",
            "mes_accent_soft": "#16323d",
            "shell_bg": "linear-gradient(180deg, #0f171b 0%, #142128 48%, #18262e 100%)",
            "block_bg": "rgba(18, 28, 33, 0.72)",
            "hero_bg": "linear-gradient(135deg, #123340 0%, #1f4858 50%, #406a5e 100%)",
            "hero_ink": "#f2f8f8",
            "header_bg": "rgba(13, 20, 26, 0.92)",
            "header_border": "rgba(126, 195, 210, 0.14)",
            "header_ink": "#d7e8eb",
            "sidebar_bg": "linear-gradient(180deg, #152128 0%, #1c2a31 100%)",
            "sidebar_surface": "rgba(24, 38, 44, 0.96)",
            "sidebar_dropzone": "rgba(27, 43, 50, 0.98)",
            "sidebar_button": "#243841",
            "empty_bg": "rgba(21, 33, 39, 0.86)",
        }

    return {
        "mes_ink": "#20363d",
        "mes_ink_soft": "#5b6f74",
        "mes_paper": "#fcfbf7",
        "mes_panel": "#f5f1e9",
        "mes_panel_strong": "#ece5d8",
        "mes_line": "rgba(32, 54, 61, 0.12)",
        "mes_shadow": "rgba(32, 54, 61, 0.08)",
        "mes_accent": "#2e5b6b",
        "mes_accent_soft": "#deebef",
        "shell_bg": "linear-gradient(180deg, #f6f3ed 0%, #edf2ef 48%, #e9eff3 100%)",
        "block_bg": "rgba(252, 251, 247, 0.72)",
        "hero_bg": "linear-gradient(135deg, #203943 0%, #2f5967 50%, #5f7d6d 100%)",
        "hero_ink": "#f8f7f2",
        "header_bg": "rgba(248, 246, 240, 0.92)",
        "header_border": "rgba(32, 54, 61, 0.08)",
        "header_ink": "#20363d",
        "sidebar_bg": "linear-gradient(180deg, #eee8dc 0%, #e6eeea 100%)",
        "sidebar_surface": "rgba(252, 251, 247, 0.96)",
        "sidebar_dropzone": "rgba(252, 251, 247, 0.98)",
        "sidebar_button": "#eef3f0",
        "empty_bg": "rgba(255, 255, 255, 0.7)",
    }


def _render_theme(theme_mode: str) -> None:
    tokens = _get_theme_tokens(theme_mode)
    chart_bg = "#0f141c" if theme_mode == "Dark" else "#fffdf8"
    chart_text = "#edf4f5" if theme_mode == "Dark" else "#20363d"
    chart_grid = "rgba(215, 232, 235, 0.14)" if theme_mode == "Dark" else "rgba(32, 54, 61, 0.12)"
    control_bg = "#243841" if theme_mode == "Dark" else "#ffffff"
    control_border = "rgba(126, 195, 210, 0.18)" if theme_mode == "Dark" else "rgba(32, 54, 61, 0.18)"
    st.markdown(
        f"""
        <style>
        :root {{
            --mes-ink: {tokens['mes_ink']};
            --mes-ink-soft: {tokens['mes_ink_soft']};
            --mes-paper: {tokens['mes_paper']};
            --mes-panel: {tokens['mes_panel']};
            --mes-panel-strong: {tokens['mes_panel_strong']};
            --mes-line: {tokens['mes_line']};
            --mes-shadow: {tokens['mes_shadow']};
            --mes-accent: {tokens['mes_accent']};
            --mes-accent-soft: {tokens['mes_accent_soft']};
            --severity-high-bg: #fbe5e5;
            --severity-high-fg: #a83131;
            --severity-medium-bg: #fff0dc;
            --severity-medium-fg: #b86514;
            --severity-low-bg: #e4f3e6;
            --severity-low-fg: #1f7a37;
        }}
        .stApp {{
            background: {tokens['shell_bg']};
            color: var(--mes-ink);
        }}
        [data-testid="stHeader"] {{
            background: {tokens['header_bg']} !important;
            border-bottom: 1px solid {tokens['header_border']};
        }}
        [data-testid="stHeader"] *,
        [data-testid="stToolbar"] *,
        [data-testid="stDecoration"] * {{
            color: {tokens['header_ink']} !important;
        }}
        [data-testid="stHeaderActionElements"] button,
        [data-testid="stToolbar"] button {{
            background: transparent !important;
            border: 1px solid transparent !important;
            box-shadow: none !important;
        }}
        .main .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 2.4rem;
            background: {tokens['block_bg']};
            border-radius: 28px;
            box-shadow: 0 18px 44px var(--mes-shadow);
        }}
        .stApp .stMarkdown,
        .stApp label,
        .stApp p,
        .stApp li,
        .stApp span,
        .stApp div {{
            color: var(--mes-ink);
        }}
        .hero {{
            background: {tokens['hero_bg']};
            border-radius: 24px;
            padding: 1.6rem 1.8rem;
            color: {tokens['hero_ink']};
            box-shadow: 0 20px 48px var(--mes-shadow);
            margin-bottom: 1rem;
        }}
        .hero,
        .hero * {{
            color: {tokens['hero_ink']} !important;
        }}
        .hero h1 {{
            font-size: 2.5rem;
            font-weight: 800;
            letter-spacing: 0.01em;
            text-shadow: 0 2px 10px rgba(12, 24, 29, 0.16);
        }}
        .hero h1,
        .hero p {{
            margin: 0;
        }}
        .hero p {{
            margin-top: 0.55rem;
            max-width: 58rem;
            line-height: 1.55;
        }}
        .section-card {{
            background: color-mix(in srgb, var(--mes-paper) 94%, transparent);
            border: 1px solid var(--mes-line);
            border-radius: 22px;
            padding: 1.15rem 1.2rem;
            box-shadow: 0 12px 28px var(--mes-shadow);
            margin-bottom: 1rem;
        }}
        .section-title {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.6rem;
        }}
        .section-title h3 {{
            margin: 0;
            font-size: 1.05rem;
            letter-spacing: 0.02em;
        }}
        .section-subtitle {{
            color: var(--mes-ink-soft) !important;
            font-size: 0.92rem;
            margin-bottom: 0.9rem;
        }}
        .metric-card {{
            background: color-mix(in srgb, var(--mes-paper) 96%, transparent);
            border: 1px solid var(--mes-line);
            border-radius: 20px;
            padding: 1rem 1.05rem;
            min-height: 135px;
            box-shadow: 0 10px 24px var(--mes-shadow);
        }}
        .metric-card .label {{
            font-size: 0.82rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--mes-ink-soft);
        }}
        .metric-card .value {{
            font-size: 1.8rem;
            font-weight: 700;
            margin: 0.3rem 0 0.35rem;
        }}
        .metric-card .meta {{
            color: var(--mes-ink-soft);
            font-size: 0.92rem;
            line-height: 1.45;
        }}
        .signal-card {{
            background: var(--mes-paper);
            border: 1px solid var(--mes-line);
            border-radius: 18px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 8px 22px var(--mes-shadow);
        }}
        .signal-card h4 {{
            margin: 0 0 0.3rem;
            font-size: 1rem;
        }}
        .signal-card p {{
            margin: 0.2rem 0;
            line-height: 1.45;
        }}
        .signal-meta {{
            color: var(--mes-ink-soft) !important;
            font-size: 0.88rem;
        }}
        .severity-pill {{
            display: inline-block;
            padding: 0.24rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }}
        .severity-high {{
            background: var(--severity-high-bg);
            color: var(--severity-high-fg) !important;
        }}
        .severity-medium {{
            background: var(--severity-medium-bg);
            color: var(--severity-medium-fg) !important;
        }}
        .severity-low {{
            background: var(--severity-low-bg);
            color: var(--severity-low-fg) !important;
        }}
        .summary-box {{
            background: var(--mes-accent-soft);
            border: 1px solid var(--mes-line);
            border-radius: 18px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.8rem;
        }}
        .summary-box p,
        .summary-box li {{
            margin: 0.2rem 0;
        }}
        .empty-state {{
            background: {tokens['empty_bg']};
            border: 1px dashed var(--mes-line);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            color: var(--mes-ink-soft) !important;
        }}
        [data-testid="stChatMessage"] {{
            background: color-mix(in srgb, var(--mes-paper) 94%, transparent);
            border: 1px solid var(--mes-line);
            border-radius: 18px;
            padding: 0.45rem 0.75rem;
            box-shadow: 0 8px 20px var(--mes-shadow);
        }}
        [data-testid="stExpander"] {{
            background: color-mix(in srgb, var(--mes-panel) 72%, transparent);
            border: 1px solid var(--mes-line);
            border-radius: 18px;
            margin-top: 0.6rem;
            overflow: hidden;
            box-shadow: 0 10px 24px var(--mes-shadow);
        }}
        [data-testid="stExpander"] details summary {{
            background: color-mix(in srgb, var(--mes-panel-strong) 90%, transparent);
            border-bottom: 1px solid var(--mes-line);
        }}
        [data-testid="stExpander"] details summary p,
        [data-testid="stExpander"] details summary span,
        [data-testid="stExpanderToggleIcon"] {{
            color: var(--mes-accent) !important;
        }}
        [data-testid="stDataFrame"],
        .stTable {{
            background: color-mix(in srgb, var(--mes-paper) 95%, transparent);
            border-radius: 14px;
            border: 1px solid var(--mes-line);
        }}
        [data-testid="stDataFrame"] [role="columnheader"],
        [data-testid="stDataFrame"] [role="gridcell"] {{
            font-size: 0.89rem;
        }}
        [data-testid="stChatInput"] input {{
            background: color-mix(in srgb, var(--mes-paper) 96%, transparent);
            border: 1px solid var(--mes-line);
            color: var(--mes-ink);
        }}
        [data-testid="stSidebar"] {{
            background: {tokens['sidebar_bg']};
            border-right: 1px solid var(--mes-line);
        }}
        [data-testid="stSidebar"] * {{
            color: var(--mes-ink) !important;
        }}
        [data-testid="stSidebar"] section[data-testid="stFileUploaderDropzone"] {{
            background: {tokens['sidebar_dropzone']} !important;
            border: 1px dashed var(--mes-line) !important;
            border-radius: 16px !important;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
        }}
        [data-testid="stSidebar"] section[data-testid="stFileUploaderDropzone"] * {{
            color: var(--mes-ink) !important;
        }}
        [data-testid="stSidebar"] section[data-testid="stFileUploaderDropzone"] small,
        [data-testid="stSidebar"] section[data-testid="stFileUploaderDropzone"] span,
        [data-testid="stSidebar"] section[data-testid="stFileUploaderDropzone"] p {{
            color: var(--mes-ink-soft) !important;
        }}
        [data-testid="stSidebar"] section[data-testid="stFileUploaderDropzone"] button {{
            background: {tokens['sidebar_button']} !important;
            color: var(--mes-ink) !important;
            border: 1px solid var(--mes-line) !important;
            border-radius: 12px !important;
            box-shadow: none !important;
        }}
        [data-testid="stSidebar"] [data-testid="stFileUploader"],
        [data-testid="stSidebar"] [data-baseweb="select"] > div,
        [data-testid="stSidebar"] .stButton button {{
            background: {tokens['sidebar_surface']} !important;
            border: 1px solid var(--mes-line) !important;
            border-radius: 14px !important;
        }}
        [data-testid="stVegaLiteChart"] {{
            background: {chart_bg} !important;
            border: 1px solid var(--mes-line);
            border-radius: 18px;
            padding: 0.25rem;
            overflow: hidden;
        }}
        [data-testid="stVegaLiteChart"] canvas,
        [data-testid="stVegaLiteChart"] svg {{
            background: {chart_bg} !important;
            border-radius: 14px;
        }}
        [data-testid="stVegaLiteChart"] text,
        [data-testid="stVegaLiteChart"] .mark-text,
        [data-testid="stVegaLiteChart"] .role-axis-label text,
        [data-testid="stVegaLiteChart"] .role-axis-title text,
        [data-testid="stVegaLiteChart"] .role-legend-label text,
        [data-testid="stVegaLiteChart"] .role-legend-title text,
        [data-testid="stVegaLiteChart"] .role-title text {{
            fill: {chart_text} !important;
            color: {chart_text} !important;
        }}
        [data-testid="stVegaLiteChart"] .role-axis-grid line,
        [data-testid="stVegaLiteChart"] .role-axis line,
        [data-testid="stVegaLiteChart"] .role-axis path {{
            stroke: {chart_grid} !important;
        }}
        [data-testid="stVegaLiteChart"] .vega-bindings,
        [data-testid="stVegaLiteChart"] .vega-embed {{
            background: {chart_bg} !important;
        }}
        [role="radiogroup"] {{
            gap: 0.45rem !important;
            padding-bottom: 0.4rem;
        }}
        [role="radiogroup"] label {{
            background: {control_bg} !important;
            border: 1px solid {control_border} !important;
            border-radius: 999px !important;
            padding: 0.22rem 0.75rem !important;
            min-height: auto !important;
        }}
        [role="radiogroup"] label span,
        [role="radiogroup"] label p,
        [role="radiogroup"] label div {{
            color: {chart_text} !important;
            font-weight: 600;
        }}
        [role="radiogroup"] input:checked + div,
        [role="radiogroup"] label:has(input:checked) {{
            background: {tokens['mes_accent_soft']} !important;
            border-color: {tokens['mes_accent']} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _read_uploaded_table(uploaded_file: Any) -> pd.DataFrame | None:
    if uploaded_file is None:
        return None
    uploaded_file.seek(0)
    file_name = str(getattr(uploaded_file, "name", "")).lower()
    LOGGER.info("Reading uploaded MES file: %s", file_name or "unknown")
    if file_name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if file_name.endswith(".xlsx"):
        return pd.read_excel(uploaded_file)
    LOGGER.error("Unsupported uploaded file type: %s", file_name or "unknown")
    raise ValueError(f"Unsupported file type for upload: {file_name or 'unknown'}")


def _load_validated_uploaded_frame(uploaded_file: Any, spec: dict[str, Any]) -> pd.DataFrame:
    frame = _read_uploaded_table(uploaded_file)
    if frame is None:
        raise ValueError(f"{spec['display_name']} was not provided.")
    validate_columns(frame, list(spec["required_columns"]), str(spec["file_name"]))
    LOGGER.info("Validated uploaded file for %s", spec["label"])
    return frame


def _friendly_error_message(error: Exception, context: str) -> str:
    if isinstance(error, ValueError):
        return f"{context} could not be completed: {error}"
    if isinstance(error, FileNotFoundError):
        return f"{context} could not find the required source files."
    return f"{context} is temporarily unavailable. Check the application logs for details."


def _get_upload_context() -> dict[str, Any]:
    uploaded_files = {key: st.session_state.get(key) for key in UPLOAD_SPECS}
    has_any_upload = any(file is not None for file in uploaded_files.values())
    if not has_any_upload:
        return {
            "status": "default",
            "frames": None,
            "message": "Using files from data/raw until all three uploads are provided. Each upload can be CSV or XLSX.",
        }

    missing_keys = [key for key, file in uploaded_files.items() if file is None]
    if missing_keys:
        missing_labels = ", ".join(UPLOAD_SPECS[key]["label"] for key in missing_keys)
        return {
            "status": "incomplete",
            "frames": None,
            "message": f"Upload all three files to use uploaded data. Missing: {missing_labels}.",
        }

    try:
        frames = tuple(
            _load_validated_uploaded_frame(uploaded_files[key], spec)
            for key, spec in UPLOAD_SPECS.items()
        )
    except ValueError as exc:
        message = str(exc)
        if "missing columns" in message:
            message = (
                "Uploaded files could not be used because required columns are missing. "
                f"Details: {message}"
            )
        return {
            "status": "error",
            "frames": None,
            "message": message,
        }

    return {
        "status": "uploaded",
        "frames": frames,
        "message": "Using uploaded CSV/XLSX files for dashboard snapshots and agent answers in this session.",
    }


def _get_active_mes_frames(upload_context: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = upload_context.get("frames")
    if isinstance(frames, tuple) and len(frames) == 3:
        return tuple(frame.copy() for frame in frames)  # type: ignore[return-value]
    return load_mes_data()


def _get_trend_machine_options(upload_context: dict[str, Any]) -> list[str]:
    machines, production_orders, machine_logs = _get_active_mes_frames(upload_context)
    machine_ids = set()
    for frame in (machines, production_orders, machine_logs):
        if "machine_id" in frame.columns:
            machine_ids.update(frame["machine_id"].dropna().astype(str).tolist())
    return sorted(machine_ids)


def _get_trend_location_options(upload_context: dict[str, Any]) -> list[str]:
    machines, _, _ = _get_active_mes_frames(upload_context)
    if "location" not in machines.columns:
        return []
    return sorted(machines["location"].dropna().astype(str).unique().tolist())


def _get_trend_date_bounds(upload_context: dict[str, Any]) -> tuple[date | None, date | None]:
    _, production_orders, machine_logs = _get_active_mes_frames(upload_context)
    candidate_dates: list[pd.Timestamp] = []

    if "timestamp" in machine_logs.columns:
        log_timestamps = pd.to_datetime(machine_logs["timestamp"], errors="coerce").dropna()
        candidate_dates.extend(log_timestamps.tolist())
    if "end_time" in production_orders.columns:
        order_timestamps = pd.to_datetime(production_orders["end_time"], errors="coerce").dropna()
        candidate_dates.extend(order_timestamps.tolist())

    if not candidate_dates:
        return None, None

    min_date = min(candidate_dates).date()
    max_date = max(candidate_dates).date()
    return min_date, max_date


def _run_with_selected_data(callback: Callable[[], Any]) -> Any:
    upload_context = _get_upload_context()
    uploaded_frames = upload_context["frames"]
    if uploaded_frames is None:
        return callback()
    with use_mes_data_override(*uploaded_frames):
        return callback()


def _clear_trend_filters(upload_context: dict[str, Any]) -> None:
    min_date, max_date = _get_trend_date_bounds(upload_context)
    st.session_state["trend_granularity"] = "Daily"
    st.session_state["trend_machines"] = []
    st.session_state["trend_locations"] = []
    if min_date is not None and max_date is not None:
        st.session_state["trend_date_range"] = (min_date, max_date)


def _safe_analysis_call(name: str, callback: Callable[[], Any], fallback: Any) -> tuple[Any, str | None]:
    LOGGER.info("Analysis started in Streamlit bundle: %s", name)
    try:
        result = _run_with_selected_data(callback)
    except Exception as exc:
        LOGGER.exception("Analysis failed in Streamlit bundle: %s", name)
        return fallback, _friendly_error_message(exc, name)
    LOGGER.info("Analysis completed in Streamlit bundle: %s", name)
    return result, None


def _build_kpi_trend_bundle(
    granularity: str,
    selected_machines: list[str],
    selected_locations: list[str],
    start_date: date | None,
    end_date: date | None,
) -> dict[str, pd.DataFrame]:
    machines, production_orders, machine_logs = load_mes_data()

    frequency = "h" if granularity == "Hourly" else "D"
    machine_filter = set(selected_machines)
    location_filter = set(selected_locations)
    start_timestamp = pd.Timestamp(start_date) if start_date else None
    end_timestamp = (pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)) if end_date else None

    eligible_machine_ids: set[str] = set()
    if not machines.empty and "machine_id" in machines.columns:
        machine_reference = machines.copy()
        machine_reference["machine_id"] = machine_reference["machine_id"].astype(str)
        if location_filter and "location" in machine_reference.columns:
            machine_reference = machine_reference[machine_reference["location"].astype(str).isin(location_filter)]
        eligible_machine_ids = set(machine_reference["machine_id"].tolist())

    if machine_filter:
        eligible_machine_ids = eligible_machine_ids.intersection(machine_filter) if eligible_machine_ids else set(machine_filter)

    logs = machine_logs.copy()
    logs["timestamp"] = pd.to_datetime(logs.get("timestamp"), errors="coerce")
    if eligible_machine_ids and "machine_id" in logs.columns:
        logs = logs[logs["machine_id"].astype(str).isin(eligible_machine_ids)]
    if start_timestamp is not None:
        logs = logs[logs["timestamp"] >= start_timestamp]
    if end_timestamp is not None:
        logs = logs[logs["timestamp"] <= end_timestamp]
    logs = logs.dropna(subset=["timestamp"])
    if not logs.empty:
        logs["time_bucket"] = logs["timestamp"].dt.floor(frequency)
        utilization_trend = (
            logs.assign(is_running=logs["status"].fillna("Unknown").eq("Running").astype(int))
            .groupby("time_bucket", as_index=False)
            .agg(
                total_events=("machine_id", "count"),
                running_events=("is_running", "sum"),
                machine_count=("machine_id", lambda values: values.astype(str).nunique()),
            )
        )
        utilization_trend["utilization_pct"] = (
            utilization_trend["running_events"]
            / utilization_trend["total_events"].where(utilization_trend["total_events"] > 0, 1)
            * 100
        ).round(2)
        utilization_trend["severity"] = pd.cut(
            utilization_trend["utilization_pct"],
            bins=[-1, 49.99, 79.99, 1000],
            labels=["High", "Medium", "Low"],
        ).astype(str)
        utilization_trend = utilization_trend[["time_bucket", "utilization_pct", "running_events", "total_events", "machine_count", "severity"]]

        downtime_trend = (
            logs[logs["status"].fillna("Unknown").str.lower() == "stopped"]
            .groupby("time_bucket", as_index=False)
            .agg(
                downtime_events=("machine_id", "count"),
                machine_count=("machine_id", lambda values: values.astype(str).nunique()),
            )
        )
        downtime_trend["severity"] = pd.cut(
            downtime_trend["downtime_events"],
            bins=[-1, 0.99, 2.99, 999],
            labels=["Low", "Medium", "High"],
        ).astype(str)
    else:
        utilization_trend = pd.DataFrame()
        downtime_trend = pd.DataFrame()

    orders = production_orders.copy()
    orders["end_time"] = pd.to_datetime(orders.get("end_time"), errors="coerce")
    if eligible_machine_ids and "machine_id" in orders.columns:
        orders = orders[orders["machine_id"].astype(str).isin(eligible_machine_ids)]
    if start_timestamp is not None:
        orders = orders[orders["end_time"] >= start_timestamp]
    if end_timestamp is not None:
        orders = orders[orders["end_time"] <= end_timestamp]
    orders = orders.dropna(subset=["end_time"])
    if not orders.empty:
        now = pd.Timestamp.now().tz_localize(None)
        orders["time_bucket"] = orders["end_time"].dt.floor(frequency)
        orders["high_risk_order"] = (
            (orders["status"].fillna("Unknown") != "Completed") & (orders["end_time"] < now)
        ).astype(int)
        order_timeline = (
            orders.groupby("time_bucket", as_index=False)
            .agg(
                orders_due=("order_id", "count"),
                late_orders=("high_risk_order", "sum"),
                machine_count=("machine_id", lambda values: values.astype(str).nunique()),
            )
        )
        order_timeline["late_order_rate"] = (
            order_timeline["late_orders"]
            / order_timeline["orders_due"].where(order_timeline["orders_due"] > 0, 1)
        ).round(4)
        order_timeline["severity"] = pd.cut(
            order_timeline["late_order_rate"],
            bins=[-0.01, 0.0, 0.34, 1.0],
            labels=["Low", "Medium", "High"],
        ).astype(str)
    else:
        order_timeline = pd.DataFrame()

    return {
        "utilization_trend": utilization_trend,
        "downtime_trend": downtime_trend,
        "order_timeline": order_timeline,
    }


def _load_analysis_bundle(
    trend_granularity: str,
    selected_machines: list[str],
    selected_locations: list[str],
    trend_start_date: date | None,
    trend_end_date: date | None,
) -> dict[str, Any]:
    utilization_df, utilization_error = _safe_analysis_call(
        "Machine utilization analysis",
        lambda: pd.DataFrame(get_machine_utilization()),
        pd.DataFrame(),
    )
    bottleneck_df, bottleneck_error = _safe_analysis_call(
        "Bottleneck ranking",
        lambda: pd.DataFrame(get_bottleneck_machines()),
        pd.DataFrame(),
    )
    schedule_risk_df, schedule_risk_error = _safe_analysis_call(
        "Schedule-risk analysis",
        lambda: pd.DataFrame(get_schedule_risk_orders()),
        pd.DataFrame(),
    )
    downtime_df, downtime_error = _safe_analysis_call(
        "Downtime summary",
        lambda: pd.DataFrame(get_downtime_summary()),
        pd.DataFrame(),
    )
    root_cause_result, root_cause_error = _safe_analysis_call(
        "Root cause analysis",
        run_root_cause_analysis,
        (pd.DataFrame(), "Root cause summary is unavailable."),
    )
    decision_support_df, decision_support_error = _safe_analysis_call(
        "Decision-support recommendations",
        lambda: pd.DataFrame(get_root_cause_recommendations()),
        pd.DataFrame(),
    )
    actions_df, actions_error = _safe_analysis_call(
        "Action recommendations",
        get_action_recommendation_frame,
        pd.DataFrame(),
    )
    confidence_result, confidence_error = _safe_analysis_call(
        "Confidence scoring",
        get_confidence_score,
        {
            "confidence_score": 0.0,
            "data_completeness_score": 0.0,
            "matching_signals_score": 0.0,
            "consistency_score": 0.0,
            "explanation": "Confidence scoring is unavailable.",
            "details": {},
        },
    )
    trend_result, trend_error = _safe_analysis_call(
        "KPI trend analysis",
        lambda: _build_kpi_trend_bundle(
            trend_granularity,
            selected_machines,
            selected_locations,
            trend_start_date,
            trend_end_date,
        ),
        {
            "utilization_trend": pd.DataFrame(),
            "downtime_trend": pd.DataFrame(),
            "order_timeline": pd.DataFrame(),
        },
    )

    root_cause_findings_df, root_cause_summary = root_cause_result
    return {
        "utilization": utilization_df,
        "bottlenecks": bottleneck_df,
        "schedule_risk": schedule_risk_df,
        "downtime": downtime_df,
        "root_cause_findings": root_cause_findings_df,
        "root_cause_summary": root_cause_summary,
        "decision_support": decision_support_df,
        "actions": actions_df,
        "confidence": confidence_result,
        "kpi_trends": trend_result,
        "errors": {
            "utilization": utilization_error,
            "bottlenecks": bottleneck_error,
            "schedule_risk": schedule_risk_error,
            "downtime": downtime_error,
            "root_cause_findings": root_cause_error,
            "decision_support": decision_support_error,
            "actions": actions_error,
            "confidence": confidence_error,
            "kpi_trends": trend_error,
        },
    }


def _format_trace_entry(trace_entry: dict[str, Any]) -> str:
    tool_args = trace_entry.get("tool_args") or {}
    if tool_args:
        return f"{trace_entry['tool_name']}({tool_args})"
    return str(trace_entry["tool_name"])


def _severity_class(level: str) -> str:
    normalized = str(level).strip().lower()
    if normalized == "high":
        return "severity-high"
    if normalized == "medium":
        return "severity-medium"
    return "severity-low"


def _severity_badge(level: str) -> str:
    safe_label = html.escape(str(level) if level else "Low")
    return f"<span class='severity-pill {_severity_class(level)}'>{safe_label}</span>"


def _render_section_header(title: str, subtitle: str, badge_text: str | None = None) -> None:
    badge_markup = _severity_badge(badge_text) if badge_text else ""
    st.markdown(
        f"""
        <div class='section-title'>
            <h3>{html.escape(title)}</h3>
            <div>{badge_markup}</div>
        </div>
        <div class='section-subtitle'>{html.escape(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


def _render_empty_state(message: str) -> None:
    st.markdown(f"<div class='empty-state'>{html.escape(message)}</div>", unsafe_allow_html=True)


def _render_metric_card(label: str, value: str, meta: str) -> None:
    st.markdown(
        f"""
        <div class='metric-card'>
            <div class='label'>{html.escape(label)}</div>
            <div class='value'>{html.escape(value)}</div>
            <div class='meta'>{html.escape(meta)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_signal_card(title: str, severity: str, body: str, meta: str) -> None:
    st.markdown(
        f"""
        <div class='signal-card'>
            <div class='section-title'>
                <h4>{html.escape(title)}</h4>
                <div>{_severity_badge(severity)}</div>
            </div>
            <p>{html.escape(body)}</p>
            <p class='signal-meta'>{html.escape(meta)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _to_csv_download(df: pd.DataFrame) -> bytes:
    if df.empty:
        return b""
    return df.to_csv(index=False).encode("utf-8")


def _to_json_download(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, indent=2).encode("utf-8")


def _build_filtered_trend_csv(trend_bundle: dict[str, pd.DataFrame]) -> bytes:
    frames: list[pd.DataFrame] = []
    for section_name, frame in trend_bundle.items():
        if frame.empty:
            continue
        export_frame = frame.reset_index() if frame.index.name else frame.copy()
        export_frame.insert(0, "trend_section", section_name)
        frames.append(export_frame)
    if not frames:
        return b""
    return pd.concat(frames, ignore_index=True).to_csv(index=False).encode("utf-8")


def _build_filtered_trend_workbook(trend_bundle: dict[str, pd.DataFrame]) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for section_name, frame in trend_bundle.items():
            export_frame = frame.reset_index() if frame.index.name else frame.copy()
            export_frame.to_excel(writer, sheet_name=section_name[:31], index=False)
    output.seek(0)
    return output.getvalue()


def _build_upload_metadata(upload_context: dict[str, Any]) -> dict[str, str]:
    metadata = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_source_status": str(upload_context.get("status", "unknown")),
        "data_source_message": str(upload_context.get("message", "")),
    }
    for key, spec in UPLOAD_SPECS.items():
        uploaded_file = st.session_state.get(key)
        metadata[f"{spec['label']}_file"] = str(getattr(uploaded_file, "name", "default data/raw source"))
    return metadata


def _build_executive_report(bundle: dict[str, Any], upload_context: dict[str, Any]) -> str:
    utilization_df = bundle.get("utilization", pd.DataFrame())
    bottleneck_df = bundle.get("bottlenecks", pd.DataFrame())
    schedule_risk_df = bundle.get("schedule_risk", pd.DataFrame())
    root_cause_df = bundle.get("root_cause_findings", pd.DataFrame())
    actions_df = bundle.get("actions", pd.DataFrame())
    confidence = bundle.get("confidence", {})
    metadata = _build_upload_metadata(upload_context)

    total_machines = int(len(utilization_df.index)) if isinstance(utilization_df, pd.DataFrame) else 0
    total_open_orders = int(utilization_df["open_order_count"].fillna(0).sum()) if isinstance(utilization_df, pd.DataFrame) and not utilization_df.empty and "open_order_count" in utilization_df.columns else 0
    high_risk_orders = int((schedule_risk_df["risk_level"] == "High").sum()) if isinstance(schedule_risk_df, pd.DataFrame) and not schedule_risk_df.empty and "risk_level" in schedule_risk_df.columns else 0
    high_priority_actions = int((actions_df["priority"] == "High").sum()) if isinstance(actions_df, pd.DataFrame) and not actions_df.empty and "priority" in actions_df.columns else 0

    top_bottleneck_lines: list[str] = []
    if isinstance(bottleneck_df, pd.DataFrame) and not bottleneck_df.empty:
        for row in bottleneck_df.head(3).itertuples(index=False):
            top_bottleneck_lines.append(
                f"- {row.machine_id}: score {float(row.bottleneck_score):.2f}, downtime events {int(row.downtime_events)}, reason {row.bottleneck_reason}"
            )
    else:
        top_bottleneck_lines.append("- No bottleneck ranking available.")

    schedule_risk_lines: list[str] = []
    if isinstance(schedule_risk_df, pd.DataFrame) and not schedule_risk_df.empty:
        for row in schedule_risk_df.head(3).itertuples(index=False):
            schedule_risk_lines.append(
                f"- {row.order_id} on {row.machine_id}: risk {row.risk_level}, score {float(row.schedule_risk_score):.2f}, reason {row.schedule_risk_reason}"
            )
    else:
        schedule_risk_lines.append("- No schedule-risk orders identified.")

    action_lines: list[str] = []
    if isinstance(actions_df, pd.DataFrame) and not actions_df.empty:
        for row in actions_df.head(5).itertuples(index=False):
            action_lines.append(
                f"- {str(row.priority)} priority for {row.entity_type} {row.entity_id}: {row.recommendation}"
            )
    else:
        action_lines.append("- No action recommendations available.")

    root_cause_summary = str(bundle.get("root_cause_summary", "No root-cause summary available."))
    confidence_score = float(confidence.get("confidence_score", 0.0)) if isinstance(confidence, dict) else 0.0
    confidence_explanation = str(confidence.get("explanation", "Confidence scoring unavailable.")) if isinstance(confidence, dict) else "Confidence scoring unavailable."
    root_cause_count = int(len(root_cause_df.index)) if isinstance(root_cause_df, pd.DataFrame) else 0

    report = [
        "MES Executive Report",
        "====================",
        "",
        "Report Metadata",
        "---------------",
        f"Generated at: {metadata['generated_at']}",
        f"Data source status: {metadata['data_source_status']}",
        f"Data source message: {metadata['data_source_message']}",
        f"Machines file: {metadata['machines_file']}",
        f"Production orders file: {metadata['production_orders_file']}",
        f"Machine logs file: {metadata['machine_logs_file']}",
        "",
        "KPI Summary",
        "-----------",
        f"Machines tracked: {total_machines}",
        f"Open orders: {total_open_orders}",
        f"High-risk orders: {high_risk_orders}",
        f"High-priority actions: {high_priority_actions}",
        "",
        "Analysis Confidence",
        "-------------------",
        f"Overall confidence: {confidence_score:.2f}/100",
        f"Explanation: {confidence_explanation}",
        "",
        "Top Bottlenecks",
        "---------------",
        *top_bottleneck_lines,
        "",
        "Schedule Risk",
        "-------------",
        *schedule_risk_lines,
        "",
        "Root Cause Summary",
        "------------------",
        f"Findings count: {root_cause_count}",
        root_cause_summary,
        "",
        "Recommended Actions",
        "-------------------",
        *action_lines,
    ]
    return "\n".join(report).encode("utf-8").decode("utf-8")


def _build_simple_pdf_report(text: str) -> bytes:
    def _escape_pdf_text(value: str) -> str:
        return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def _wrap_line(value: str, width: int = 92) -> list[str]:
        if not value:
            return [""]
        return [value[index:index + width] for index in range(0, len(value), width)]

    wrapped_lines: list[str] = []
    for raw_line in text.splitlines():
        wrapped_lines.extend(_wrap_line(raw_line))

    lines_per_page = 46
    pages = [wrapped_lines[index:index + lines_per_page] for index in range(0, len(wrapped_lines), lines_per_page)] or [[""]]

    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    page_numbers: list[int] = []
    next_object_number = 4

    for page_lines in pages:
        content_commands = ["BT", "/F1 10 Tf", "50 770 Td", "14 TL"]
        first_line = True
        for line in page_lines:
            escaped = _escape_pdf_text(line)
            if first_line:
                content_commands.append(f"({escaped}) Tj")
                first_line = False
            else:
                content_commands.append("T*")
                content_commands.append(f"({escaped}) Tj")
        content_commands.append("ET")
        content_stream = "\n".join(content_commands).encode("latin-1", errors="replace")

        content_object_number = next_object_number
        page_object_number = next_object_number + 1
        next_object_number += 2

        objects[content_object_number] = (
            f"<< /Length {len(content_stream)} >>\nstream\n".encode("latin-1")
            + content_stream
            + b"\nendstream"
        )
        objects[page_object_number] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] ".encode("latin-1")
            + f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_object_number} 0 R >>".encode("latin-1")
        )
        page_numbers.append(page_object_number)

    page_refs = " ".join(f"{page_number} 0 R" for page_number in page_numbers)
    objects[2] = f"<< /Type /Pages /Kids [{page_refs}] /Count {len(page_numbers)} >>".encode("latin-1")

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for object_number in range(1, max(objects) + 1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_number} 0 obj\n".encode("latin-1"))
        pdf.extend(objects[object_number])
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF".encode("latin-1")
    )
    return bytes(pdf)


def _build_analysis_workbook(bundle: dict[str, Any], upload_context: dict[str, Any]) -> bytes:
    output = io.BytesIO()
    metadata = pd.DataFrame(list(_build_upload_metadata(upload_context).items()), columns=["field", "value"])
    confidence = bundle.get("confidence", {})
    confidence_df = pd.DataFrame([confidence]) if isinstance(confidence, dict) else pd.DataFrame()
    root_cause_df = bundle.get("root_cause_findings", pd.DataFrame())
    actions_df = bundle.get("actions", pd.DataFrame())

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        metadata.to_excel(writer, sheet_name="metadata", index=False)
        confidence_df.to_excel(writer, sheet_name="confidence", index=False)
        root_cause_df.to_excel(writer, sheet_name="root_causes", index=False)
        actions_df.to_excel(writer, sheet_name="actions", index=False)

    output.seek(0)
    return output.getvalue()


def _format_root_cause_summary(summary: str) -> str:
    lines = [line.strip() for line in summary.splitlines() if line.strip()]
    body_lines = [line for line in lines if not line.startswith("MES Root Cause Summary") and not set(line) <= {"="}]
    if not body_lines:
        return "<div class='summary-box'>No critical MES root causes were detected in the current dataset.</div>"
    items = "".join(f"<li>{html.escape(line)}</li>" for line in body_lines[:6])
    return f"<div class='summary-box'><ul>{items}</ul></div>"


def _bottleneck_severity(score: float) -> str:
    if score >= 10:
        return "High"
    if score >= 5:
        return "Medium"
    return "Low"


def _prepare_utilization_chart(utilization_df: pd.DataFrame) -> pd.DataFrame:
    if utilization_df.empty or not {"machine_id", "utilization_pct"}.issubset(utilization_df.columns):
        return pd.DataFrame()
    return utilization_df[
        ["machine_id", "utilization_pct"]
    ].sort_values(by=["utilization_pct", "machine_id"], ascending=[False, True]).head(8).set_index("machine_id")


def _prepare_bottleneck_chart(bottleneck_df: pd.DataFrame) -> pd.DataFrame:
    if bottleneck_df.empty or not {"machine_id", "bottleneck_score"}.issubset(bottleneck_df.columns):
        return pd.DataFrame()
    return bottleneck_df[
        ["machine_id", "bottleneck_score"]
    ].sort_values(by=["bottleneck_score", "machine_id"], ascending=[False, True]).head(8).set_index("machine_id")


def _prepare_schedule_risk_chart(schedule_risk_df: pd.DataFrame) -> pd.DataFrame:
    if schedule_risk_df.empty or "risk_level" not in schedule_risk_df.columns:
        return pd.DataFrame()
    ordered_levels = ["High", "Medium", "Low"]
    risk_counts = schedule_risk_df["risk_level"].fillna("Low").value_counts()
    risk_chart = pd.DataFrame(
        {
            "order_count": [int(risk_counts.get(level, 0)) for level in ordered_levels],
        },
        index=ordered_levels,
    )
    if int(risk_chart["order_count"].sum()) == 0:
        return pd.DataFrame()
    return risk_chart


def _chart_type_key(chart_title: str) -> str:
    return chart_title.lower().replace(" ", "_").replace("-", "_")


def _get_chart_theme(theme_mode: str) -> dict[str, str]:
    if theme_mode == "Dark":
        return {
            "background": "#0f141c",
            "axis": "#d7e8eb",
            "grid": "rgba(215, 232, 235, 0.14)",
            "title": "#edf4f5",
            "accent": "#7ec3d2",
            "accent_soft": "#8cc9d6",
        }
    return {
        "background": "#fffdf8",
        "axis": "#20363d",
        "grid": "rgba(32, 54, 61, 0.12)",
        "title": "#20363d",
        "accent": "#2e5b6b",
        "accent_soft": "#5ea4c1",
    }


def _render_kpi_chart_block(
    title: str,
    subtitle: str,
    chart_df: pd.DataFrame,
    value_label: str,
    theme_mode: str,
) -> None:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    _render_section_header(title, subtitle)
    chart_type = st.radio(
        f"{title} chart type",
        SNAPSHOT_CHART_TYPES,
        index=0,
        key=f"snapshot_{_chart_type_key(title)}",
        label_visibility="collapsed",
        horizontal=True,
    )
    if chart_df.empty:
        _render_empty_state(f"No {value_label.lower()} chart is available for the current dataset.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    plot_df = chart_df.reset_index()
    category_field = str(plot_df.columns[0])
    value_field = str(plot_df.columns[1])
    chart_theme = _get_chart_theme(theme_mode)
    base_encoding = {
        "tooltip": [
            {"field": category_field, "type": "nominal", "title": category_field.replace("_", " ").title()},
            {"field": value_field, "type": "quantitative", "title": value_field.replace("_", " ").title()},
        ]
    }

    if chart_type == "Pie":
        spec = {
            "mark": {"type": "arc", "outerRadius": 105, "innerRadius": 28},
            "encoding": {
                "theta": {"field": value_field, "type": "quantitative"},
                "color": {
                    "field": category_field,
                    "type": "nominal",
                    "scale": {"scheme": "tealblues"},
                    "legend": {"title": category_field.replace("_", " ").title(), "orient": "bottom"},
                },
                **base_encoding,
            },
            "height": 280,
            "background": chart_theme["background"],
        }
    else:
        mark_type = "bar" if chart_type == "Bar" else "line"
        spec = {
            "mark": {"type": mark_type, "point": True, "strokeWidth": 3, "color": chart_theme["accent_soft"]},
            "encoding": {
                "x": {
                    "field": category_field,
                    "type": "nominal",
                    "sort": None,
                    "title": category_field.replace("_", " ").title(),
                    "axis": {"labelAngle": -35, "labelLimit": 120},
                },
                "y": {
                    "field": value_field,
                    "type": "quantitative",
                    "title": value_field.replace("_", " ").title(),
                },
                **base_encoding,
            },
            "height": 280,
            "background": chart_theme["background"],
        }
    spec["config"] = {
        "view": {"stroke": "transparent"},
        "axis": {
            "labelColor": chart_theme["axis"],
            "titleColor": chart_theme["title"],
            "gridColor": chart_theme["grid"],
            "labelFontSize": 12,
            "titleFontSize": 13,
        },
        "legend": {
            "labelColor": chart_theme["axis"],
            "titleColor": chart_theme["title"],
            "labelFontSize": 12,
            "titleFontSize": 13,
        },
    }
    st.vega_lite_chart(plot_df, spec, use_container_width=True)
    st.caption(f"Showing the current {value_label.lower()} snapshot from the active MES dataset.")
    st.markdown("</div>", unsafe_allow_html=True)


def _render_trend_threshold_legend(threshold_text: str) -> None:
    st.caption(threshold_text)


def _render_kpi_trend_block(
    title: str,
    subtitle: str,
    chart_df: pd.DataFrame,
    value_column: str,
    y_title: str,
    threshold_lines: list[dict[str, Any]],
    threshold_text: str,
    tooltip_fields: list[str],
    theme_mode: str,
) -> None:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    _render_section_header(title, subtitle)
    chart_type = st.radio(
        f"{title} chart type",
        TREND_CHART_TYPES,
        index=0,
        key=f"trend_{_chart_type_key(title)}",
        label_visibility="collapsed",
        horizontal=True,
    )
    if chart_df.empty:
        _render_empty_state("No time-based trend data is available for the current dataset.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    chart_theme = _get_chart_theme(theme_mode)
    tooltip = [{"field": "time_bucket", "type": "temporal", "title": "Time"}]
    for field in tooltip_fields:
        tooltip.append({"field": field, "type": "quantitative", "title": field.replace("_", " ").title()})
    tooltip.append({"field": "severity", "type": "nominal", "title": "Severity"})

    main_mark: dict[str, Any]
    if chart_type == "Area":
        main_mark = {"type": "area", "line": {"color": chart_theme["accent_soft"], "strokeWidth": 2}, "color": chart_theme["accent"], "opacity": 0.30}
    elif chart_type == "Bar":
        main_mark = {"type": "bar", "cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4}
    else:
        main_mark = {"type": "line", "strokeWidth": 3, "color": chart_theme["accent_soft"], "point": True}

    spec = {
        "layer": [
            {
                "mark": main_mark,
                "encoding": {
                    "x": {"field": "time_bucket", "type": "temporal", "title": "Time"},
                    "y": {"field": value_column, "type": "quantitative", "title": y_title},
                    "color": {
                        "field": "severity",
                        "type": "nominal",
                        "scale": {
                            "domain": ["Low", "Medium", "High"],
                            "range": ["#1f7a37", "#b86514", "#a83131"],
                        },
                        "legend": {"title": "Severity", "orient": "bottom"},
                    },
                    "tooltip": tooltip,
                },
            },
            {
                "mark": {"type": "point", "filled": True, "size": 90},
                "encoding": {
                    "x": {"field": "time_bucket", "type": "temporal", "title": "Time"},
                    "y": {"field": value_column, "type": "quantitative", "title": y_title},
                    "color": {
                        "field": "severity",
                        "type": "nominal",
                        "scale": {
                            "domain": ["Low", "Medium", "High"],
                            "range": ["#1f7a37", "#b86514", "#a83131"],
                        },
                        "legend": None,
                    },
                    "tooltip": tooltip,
                },
            },
            {
                "data": {"values": threshold_lines},
                "mark": {"type": "rule", "strokeDash": [5, 5], "strokeWidth": 1.5},
                "encoding": {
                    "y": {"field": "value", "type": "quantitative"},
                    "color": {
                        "field": "label",
                        "type": "nominal",
                        "scale": {
                            "domain": [line["label"] for line in threshold_lines],
                            "range": [line["color"] for line in threshold_lines],
                        },
                        "legend": None,
                    },
                },
            },
        ],
        "height": 260,
        "background": chart_theme["background"],
        "config": {
            "view": {"stroke": "transparent"},
            "axis": {
                "labelFontSize": 12,
                "titleFontSize": 13,
                "gridColor": chart_theme["grid"],
                "labelColor": chart_theme["axis"],
                "titleColor": chart_theme["title"],
            },
            "legend": {
                "labelFontSize": 12,
                "titleFontSize": 13,
                "labelColor": chart_theme["axis"],
                "titleColor": chart_theme["title"],
            },
        },
    }
    st.vega_lite_chart(chart_df, spec, use_container_width=True)
    _render_trend_threshold_legend(threshold_text)
    st.caption("Trend values are derived from timestamped logs and order dates in the active MES dataset.")
    st.markdown("</div>", unsafe_allow_html=True)


def _filter_section_df(df: pd.DataFrame, selected_machines: list[str], selected_locations: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    filtered_df = df.copy()
    if selected_machines and "machine_id" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["machine_id"].astype(str).isin(set(selected_machines))]
    if selected_locations and "location" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["location"].astype(str).isin(set(selected_locations))]
    return filtered_df.copy()


def _render_active_filter_chips(selected_locations: list[str], selected_machines: list[str], granularity: str) -> None:
    chips = [f"Granularity: {granularity}"]
    if selected_locations:
        chips.append(f"Locations: {', '.join(selected_locations)}")
    if selected_machines:
        chips.append(f"Machines: {', '.join(selected_machines)}")
    chip_markup = " ".join(
        f"<span class='severity-pill severity-medium'>{html.escape(chip)}</span>" for chip in chips
    )
    st.markdown(chip_markup, unsafe_allow_html=True)


def _render_kpi_summary(bundle: dict[str, Any]) -> None:
    utilization_df = bundle["utilization"]
    bottleneck_df = bundle["bottlenecks"]
    schedule_risk_df = bundle["schedule_risk"]
    actions_df = bundle["actions"]
    confidence = bundle["confidence"]
    trend_bundle = bundle.get("kpi_trends", {})
    errors = bundle.get("errors", {})
    selected_machines = bundle.get("selected_trend_machines", [])
    selected_locations = bundle.get("selected_trend_locations", [])
    theme_mode = str(bundle.get("theme_mode", "Light"))

    total_open_orders = 0
    if not utilization_df.empty and "open_order_count" in utilization_df.columns:
        total_open_orders = int(utilization_df["open_order_count"].fillna(0).sum())

    top_machine = None if utilization_df.empty else utilization_df.sort_values(
        by=["open_order_count", "utilization_pct"], ascending=[False, True]
    ).iloc[0]
    top_bottleneck = None if bottleneck_df.empty else bottleneck_df.iloc[0]
    high_risk_orders = 0
    if not schedule_risk_df.empty and "risk_level" in schedule_risk_df.columns:
        high_risk_orders = int((schedule_risk_df["risk_level"] == "High").sum())
    high_priority_actions = 0
    if not actions_df.empty and "priority" in actions_df.columns:
        high_priority_actions = int((actions_df["priority"] == "High").sum())

    _render_section_header(
        "KPI Summary",
        "Live operating indicators built from deterministic MES analysis modules.",
    )
    active_errors = [message for message in errors.values() if message]
    if active_errors:
        _render_empty_state("Some analyses are unavailable. Dashboard KPIs are showing only the sections that loaded successfully.")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        _render_metric_card(
            "Machines Tracked",
            str(len(utilization_df)),
            f"{total_open_orders} open orders across the current machine set.",
        )
    with col2:
        if top_machine is None:
            _render_metric_card("Most Pressured Machine", "N/A", "No utilization data is available.")
        else:
            _render_metric_card(
                "Most Pressured Machine",
                str(top_machine["machine_id"]),
                f"{top_machine['machine_type']} at {top_machine['location']} running at {top_machine['utilization_pct']:.2f}% utilization.",
            )
    with col3:
        if top_bottleneck is None:
            _render_metric_card("Top Bottleneck", "N/A", "No bottleneck ranking is available.")
        else:
            _render_metric_card(
                "Top Bottleneck",
                str(top_bottleneck["machine_id"]),
                f"Score {top_bottleneck['bottleneck_score']:.2f} with {int(top_bottleneck['downtime_events'])} downtime events.",
            )
    with col4:
        _render_metric_card(
            "High-Risk Orders",
            str(high_risk_orders),
            f"{high_priority_actions} high-priority actions are currently recommended.",
        )
    with col5:
        confidence_value = float(confidence.get("confidence_score", 0.0)) if isinstance(confidence, dict) else 0.0
        confidence_error = errors.get("confidence")
        confidence_meta = "Confidence scoring is unavailable."
        if not confidence_error and isinstance(confidence, dict):
            confidence_meta = str(confidence.get("explanation", "Confidence scoring is available."))
        _render_metric_card(
            "Analysis Confidence",
            f"{confidence_value:.0f}/100",
            confidence_meta,
        )

    chart_col1, chart_col2, chart_col3 = st.columns(3)
    with chart_col1:
        _render_kpi_chart_block(
            "Machine Utilization View",
            "Top machines by current utilization percentage.",
            _prepare_utilization_chart(utilization_df),
            "utilization",
            theme_mode,
        )
    with chart_col2:
        _render_kpi_chart_block(
            "Bottleneck Pressure View",
            "Highest bottleneck scores in the active machine set.",
            _prepare_bottleneck_chart(bottleneck_df),
            "bottleneck pressure",
            theme_mode,
        )
    with chart_col3:
        _render_kpi_chart_block(
            "Schedule Risk Mix",
            "Distribution of high, medium, and low schedule-risk orders.",
            _prepare_schedule_risk_chart(schedule_risk_df),
            "schedule risk",
            theme_mode,
        )

    trend_error = errors.get("kpi_trends")
    if trend_error:
        _render_empty_state(trend_error)
        return

    if selected_locations or selected_machines:
        filter_parts: list[str] = []
        if selected_locations:
            filter_parts.append(f"locations: {', '.join(selected_locations)}")
        if selected_machines:
            filter_parts.append(f"machines: {', '.join(selected_machines)}")
        st.caption(f"Trend charts and detailed sections are filtered to {'; '.join(filter_parts)}")

    trend_col1, trend_col2, trend_col3 = st.columns(3)
    with trend_col1:
        _render_kpi_trend_block(
            "Utilization Trend",
            "Running-event utilization trend over timestamped machine logs.",
            trend_bundle.get("utilization_trend", pd.DataFrame()) if isinstance(trend_bundle, dict) else pd.DataFrame(),
            "utilization_pct",
            "Utilization %",
            [
                {"value": 50, "label": "Critical", "color": "#a83131"},
                {"value": 80, "label": "Healthy", "color": "#1f7a37"},
            ],
            "Thresholds: below 50% = critical, 50% to 79% = watch, 80% or higher = healthy.",
            ["utilization_pct", "running_events", "total_events", "machine_count"],
            theme_mode,
        )
    with trend_col2:
        _render_kpi_trend_block(
            "Downtime Trend",
            "Stopped-event volume over time from machine logs.",
            trend_bundle.get("downtime_trend", pd.DataFrame()) if isinstance(trend_bundle, dict) else pd.DataFrame(),
            "downtime_events",
            "Downtime Events",
            [
                {"value": 1, "label": "Watch", "color": "#b86514"},
                {"value": 3, "label": "Critical", "color": "#a83131"},
            ],
            "Thresholds: 1 to 2 events = watch, 3 or more events = critical.",
            ["downtime_events", "machine_count"],
            theme_mode,
        )
    with trend_col3:
        _render_kpi_trend_block(
            "Late Order Trend",
            "Late-order rate over time from the active order due-date set.",
            trend_bundle.get("order_timeline", pd.DataFrame()) if isinstance(trend_bundle, dict) else pd.DataFrame(),
            "late_order_rate",
            "Late Order Rate",
            [
                {"value": 0.01, "label": "Watch", "color": "#b86514"},
                {"value": 0.35, "label": "Critical", "color": "#a83131"},
            ],
            "Thresholds: 0% = healthy, above 0% = watch, 35% or higher late rate = critical.",
            ["late_orders", "orders_due", "machine_count", "late_order_rate"],
            theme_mode,
        )


def _render_confidence_section(bundle: dict[str, Any]) -> None:
    confidence = bundle["confidence"]
    section_error = bundle.get("errors", {}).get("confidence")
    confidence_score = float(confidence.get("confidence_score", 0.0)) if isinstance(confidence, dict) else 0.0
    badge = "High" if confidence_score >= 80 else "Medium" if confidence_score >= 60 else "Low"

    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    _render_section_header(
        "Analysis Confidence",
        "Confidence scoring based on source completeness, corroborating MES signals, and cross-dataset consistency.",
        badge,
    )
    if section_error:
        _render_empty_state(section_error)
        st.markdown("</div>", unsafe_allow_html=True)
        return
    if not isinstance(confidence, dict):
        _render_empty_state("Confidence scoring is unavailable for the current dataset.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    explanation = str(confidence.get("explanation", "Confidence scoring is available."))
    st.markdown(
        f"<div class='summary-box'><p><strong>Overall confidence:</strong> {confidence_score:.2f}/100</p><p>{html.escape(explanation)}</p></div>",
        unsafe_allow_html=True,
    )

    detail_col1, detail_col2, detail_col3 = st.columns(3)
    with detail_col1:
        _render_metric_card(
            "Data Completeness",
            f"{float(confidence.get('data_completeness_score', 0.0)):.0f}/100",
            "Coverage of required MES fields and usable row content.",
        )
    with detail_col2:
        _render_metric_card(
            "Matching Signals",
            f"{float(confidence.get('matching_signals_score', 0.0)):.0f}/100",
            "How often utilization, downtime, bottlenecks, and delay signals reinforce each other.",
        )
    with detail_col3:
        _render_metric_card(
            "Consistency",
            f"{float(confidence.get('consistency_score', 0.0)):.0f}/100",
            "Alignment between machines, orders, and log evidence.",
        )

    details = confidence.get("details", {}) if isinstance(confidence, dict) else {}
    with st.expander("Detailed confidence breakdown", expanded=False):
        if details:
            st.json(details)
        else:
            _render_empty_state("No confidence detail breakdown is available.")
    st.download_button(
        "Download confidence summary",
        data=_to_json_download(confidence),
        file_name="mes_confidence_summary.json",
        mime="application/json",
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


def _render_bottleneck_section(bundle: dict[str, Any]) -> None:
    bottleneck_df = _filter_section_df(
        bundle["bottlenecks"],
        bundle.get("selected_trend_machines", []),
        bundle.get("selected_trend_locations", []),
    )
    section_error = bundle.get("errors", {}).get("bottlenecks")
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    top_severity = None
    if not bottleneck_df.empty:
        top_severity = _bottleneck_severity(float(bottleneck_df.iloc[0]["bottleneck_score"]))
    _render_section_header(
        "Current Bottleneck Ranking",
        "Ranked by downtime, load pressure, utilization drag, and cycle-time impact.",
        top_severity,
    )
    if section_error:
        _render_empty_state(section_error)
        st.markdown("</div>", unsafe_allow_html=True)
        return
    if bottleneck_df.empty:
        _render_empty_state("No bottleneck ranking is available for the current dataset.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    for row in bottleneck_df.head(3).itertuples(index=False):
        severity = _bottleneck_severity(float(row.bottleneck_score))
        _render_signal_card(
            f"Machine {row.machine_id}",
            severity,
            f"Bottleneck score {row.bottleneck_score:.2f} with {row.open_order_count} open orders and {row.downtime_events} downtime events.",
            str(row.bottleneck_reason),
        )

    with st.expander("Detailed bottleneck analysis", expanded=False):
        detail_df = bottleneck_df.copy()
        detail_df["severity"] = detail_df["bottleneck_score"].apply(_bottleneck_severity)
        st.dataframe(
            detail_df[
                [
                    "machine_id",
                    "machine_type",
                    "location",
                    "open_order_count",
                    "downtime_events",
                    "utilization_pct",
                    "avg_cycle_time",
                    "bottleneck_score",
                    "severity",
                    "bottleneck_reason",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def _render_schedule_risk_section(bundle: dict[str, Any]) -> None:
    schedule_risk_df = _filter_section_df(
        bundle["schedule_risk"],
        bundle.get("selected_trend_machines", []),
        bundle.get("selected_trend_locations", []),
    )
    section_error = bundle.get("errors", {}).get("schedule_risk")
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    top_badge = None if schedule_risk_df.empty else str(schedule_risk_df.iloc[0].get("risk_level", "Low"))
    _render_section_header(
        "Current Schedule-Risk Orders",
        "Orders with the highest late-delivery or execution risk based on machine conditions and status.",
        top_badge,
    )
    if section_error:
        _render_empty_state(section_error)
        st.markdown("</div>", unsafe_allow_html=True)
        return
    if schedule_risk_df.empty:
        _render_empty_state("No schedule-risk orders were identified for the current dataset.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    for row in schedule_risk_df.head(3).itertuples(index=False):
        _render_signal_card(
            f"Order {row.order_id}",
            str(row.risk_level),
            f"Machine {row.machine_id} is carrying this order with score {row.schedule_risk_score:.2f} and {row.downtime_events} downtime events.",
            str(row.schedule_risk_reason),
        )

    with st.expander("Detailed schedule-risk analysis", expanded=False):
        st.dataframe(
            schedule_risk_df[
                [
                    "order_id",
                    "machine_id",
                    "status",
                    "quantity",
                    "end_time",
                    "is_late",
                    "risk_level",
                    "utilization_pct",
                    "downtime_events",
                    "schedule_risk_score",
                    "schedule_risk_reason",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def _render_root_cause_section(bundle: dict[str, Any]) -> None:
    findings_df = _filter_section_df(
        bundle["root_cause_findings"],
        bundle.get("selected_trend_machines", []),
        bundle.get("selected_trend_locations", []),
    )
    decision_support_df = bundle["decision_support"]
    summary_text = str(bundle["root_cause_summary"])
    section_error = bundle.get("errors", {}).get("root_cause_findings")
    decision_support_error = bundle.get("errors", {}).get("decision_support")
    top_badge = None if findings_df.empty else str(findings_df.iloc[0].get("severity", "Low"))

    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    _render_section_header(
        "Root Cause Summary",
        "Deterministic root-cause findings tied to machine signals, delayed orders, and stoppage evidence.",
        top_badge,
    )
    if section_error:
        _render_empty_state(section_error)
        st.markdown("</div>", unsafe_allow_html=True)
        return
    if findings_df.empty:
        _render_empty_state("No root-cause findings were generated from the current dataset.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    st.markdown(_format_root_cause_summary(summary_text), unsafe_allow_html=True)
    for row in findings_df.head(3).itertuples(index=False):
        identifier = f"machine {row.machine_id}" if row.scope == "Machine" else f"order {row.order_id}"
        _render_signal_card(
            f"{row.root_cause_type} for {identifier}",
            str(row.severity),
            str(row.summary),
            str(row.evidence),
        )

    with st.expander("Detailed root-cause findings", expanded=False):
        st.dataframe(
            findings_df[
                [
                    "scope",
                    "machine_id",
                    "order_id",
                    "root_cause_type",
                    "severity",
                    "bottleneck_risk",
                    "summary",
                    "evidence",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )
    with st.expander("Detailed decision-support recommendations", expanded=False):
        if decision_support_error:
            _render_empty_state(decision_support_error)
        elif decision_support_df.empty:
            _render_empty_state("No decision-support recommendations are available.")
        else:
            st.dataframe(
                decision_support_df[
                    [
                        "scope",
                        "severity",
                        "machine_id",
                        "order_id",
                        "issue_category",
                        "likely_root_cause",
                        "recommended_action",
                        "recommended_owner",
                        "evidence",
                    ]
                ],
                hide_index=True,
                use_container_width=True,
            )
    st.download_button(
        "Download root-cause summary",
        data=str(summary_text).encode("utf-8"),
        file_name="mes_root_cause_summary.txt",
        mime="text/plain",
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


def _render_actions_section(bundle: dict[str, Any]) -> None:
    actions_df = _filter_section_df(
        bundle["actions"],
        bundle.get("selected_trend_machines", []),
        bundle.get("selected_trend_locations", []),
    )
    section_error = bundle.get("errors", {}).get("actions")
    top_badge = None if actions_df.empty else str(actions_df.iloc[0].get("priority", "Low"))
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    _render_section_header(
        "Recommended Actions",
        "Operational actions generated from rule-based MES recommendations, ready for planner and shop-floor follow-up.",
        top_badge,
    )
    if section_error:
        _render_empty_state(section_error)
        st.markdown("</div>", unsafe_allow_html=True)
        return
    if actions_df.empty:
        _render_empty_state("No rule-based recommended actions were produced for the current dataset.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    for row in actions_df.head(4).itertuples(index=False):
        _render_signal_card(
            f"{str(row.entity_type).title()} {row.entity_id}",
            str(row.priority),
            str(row.recommendation),
            f"Issue: {row.issue} Evidence: {row.evidence}",
        )

    with st.expander("Detailed action recommendations", expanded=False):
        st.dataframe(
            actions_df[
                [
                    "entity_type",
                    "entity_id",
                    "priority",
                    "issue",
                    "recommendation",
                    "machine_id",
                    "order_id",
                    "source",
                    "evidence",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )
    st.download_button(
        "Download action recommendations",
        data=_to_csv_download(actions_df),
        file_name="mes_action_recommendations.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


def _ensure_message_state() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": "Ask a manufacturing question and I will inspect utilization, bottlenecks, schedule risk, root causes, and recommended actions before answering.",
                "trace": [],
            }
        ]


def _run_agent(prompt: str, model_name: str) -> dict[str, Any]:
    if not os.getenv("OPENAI_API_KEY"):
        LOGGER.error("Streamlit agent execution blocked because OPENAI_API_KEY is not set")
        raise EnvironmentError("OPENAI_API_KEY is not set for the current Streamlit process.")
    LOGGER.info("Streamlit agent execution started for prompt: %s", prompt)
    try:
        result = _run_with_selected_data(lambda: ask_mes_agent_detailed(prompt, model_name=model_name))
    except Exception:
        LOGGER.exception("Streamlit agent execution failed for prompt: %s", prompt)
        raise
    LOGGER.info("Streamlit agent execution completed for prompt: %s", prompt)
    return result


def _render_chat_panel(selected_model: str) -> None:
    _ensure_message_state()
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    _render_section_header(
        "Agent Chat Panel",
        "Question-driven MES analysis using the same tool orchestration as the CLI agent.",
    )

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("trace"):
                with st.expander("Tool trace", expanded=False):
                    for index, trace_entry in enumerate(message["trace"], start=1):
                        st.markdown(f"{index}. {_format_trace_entry(trace_entry)}")

    prompt = st.chat_input("Ask the MES agent about current production performance")
    if not prompt and "pending_prompt" in st.session_state:
        prompt = st.session_state.pop("pending_prompt")

    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt, "trace": []})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing machine and order data..."):
                try:
                    agent_result = _run_agent(prompt, selected_model)
                    response = str(agent_result["response"])
                    tool_trace = list(agent_result.get("tool_trace", []))
                except Exception as exc:
                    response = _friendly_error_message(exc, "Agent answer")
                    tool_trace = []
            st.markdown(response)
            if tool_trace:
                with st.expander("Tool trace", expanded=False):
                    for index, trace_entry in enumerate(tool_trace, start=1):
                        st.markdown(f"{index}. {_format_trace_entry(trace_entry)}")
        st.session_state["messages"].append({"role": "assistant", "content": response, "trace": tool_trace})

    st.markdown("</div>", unsafe_allow_html=True)


def _render_recent_traces() -> None:
    with st.sidebar.expander("Recent tool traces", expanded=False):
        assistant_messages = [
            message
            for message in st.session_state.get("messages", [])
            if message["role"] == "assistant" and message.get("trace")
        ]
        if not assistant_messages:
            st.caption("No tool calls recorded yet.")
            return
        for message in reversed(assistant_messages[-5:]):
            preview = message["content"].splitlines()[0][:80]
            st.markdown(f"**{preview}**")
            for trace_entry in message["trace"]:
                st.caption(_format_trace_entry(trace_entry))


st.markdown(
    """
    <div class='hero'>
        <h1>MES Operations Copilot</h1>
        <p>Monitor machine utilization, bottlenecks, late-order risk, root causes, and recommended actions in one Streamlit workspace. The dashboard keeps business logic in Python analysis modules and uses the LangChain agent only for tool-driven explanation.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("Agent Settings")
    selected_theme = st.selectbox("Appearance", ["Light", "Dark"], index=0)
    selected_model = st.selectbox("OpenAI model", AVAILABLE_MODELS, index=0)
    st.subheader("Data Source")
    st.file_uploader("machines data", type=["csv", "xlsx"], key="machines_upload")
    st.file_uploader("production orders data", type=["csv", "xlsx"], key="orders_upload")
    st.file_uploader("machine logs data", type=["csv", "xlsx"], key="logs_upload")
    upload_context = _get_upload_context()
    if upload_context["status"] == "uploaded":
        st.success(str(upload_context["message"]))
    elif upload_context["status"] == "default":
        st.caption(str(upload_context["message"]))
    elif upload_context["status"] == "incomplete":
        st.warning(str(upload_context["message"]))
    else:
        st.error(str(upload_context["message"]))
    st.subheader("Trend Controls")
    selected_trend_granularity = st.selectbox(
        "Trend granularity",
        TREND_GRANULARITY_OPTIONS,
        index=1,
        key="trend_granularity",
        help="Choose whether KPI trends are bucketed hourly or daily.",
    )
    trend_machine_options = _get_trend_machine_options(upload_context)
    trend_location_options = _get_trend_location_options(upload_context)
    min_trend_date, max_trend_date = _get_trend_date_bounds(upload_context)
    default_date_range: tuple[date, date] | None = None
    if min_trend_date is not None and max_trend_date is not None:
        default_date_range = (min_trend_date, max_trend_date)
    selected_trend_date_range = st.date_input(
        "Trend date range",
        value=default_date_range,
        min_value=min_trend_date,
        max_value=max_trend_date,
        key="trend_date_range",
        help="Filter KPI trend charts to a specific date window.",
    )
    selected_trend_locations = st.multiselect(
        "Locations to include",
        options=trend_location_options,
        default=[],
        key="trend_locations",
        help="Leave empty to include all locations, or filter KPI trends to selected plant locations.",
    )
    selected_trend_machines = st.multiselect(
        "Machines to include",
        options=trend_machine_options,
        default=[],
        key="trend_machines",
        help="Leave empty to include all machines, or filter KPI trends to selected machines.",
    )
    _render_active_filter_chips(selected_trend_locations, selected_trend_machines, selected_trend_granularity)
    if st.button("Reset trend filters", use_container_width=True):
        _clear_trend_filters(upload_context)
        st.rerun()
    st.subheader("Suggested Prompts")
    example_prompts = [
        "Which machine is underperforming?",
        "Why is production slow?",
        "Show downtime summary",
        "Which orders are late or at risk?",
        "What is the likely root cause?",
        "What action should be recommended?",
        "How confident is the current analysis?",
        "Which plant has the most production risk right now?",
    ]
    for example_prompt in example_prompts:
        if st.button(example_prompt, use_container_width=True):
            st.session_state["pending_prompt"] = example_prompt

_render_theme(selected_theme)

_ensure_message_state()
trend_start_date: date | None = None
trend_end_date: date | None = None
if isinstance(selected_trend_date_range, tuple) and len(selected_trend_date_range) == 2:
    trend_start_date, trend_end_date = selected_trend_date_range
elif isinstance(selected_trend_date_range, list) and len(selected_trend_date_range) == 2:
    trend_start_date, trend_end_date = selected_trend_date_range[0], selected_trend_date_range[1]
elif isinstance(selected_trend_date_range, date):
    trend_start_date = selected_trend_date_range
    trend_end_date = selected_trend_date_range

analysis_bundle = _load_analysis_bundle(
    selected_trend_granularity,
    selected_trend_machines,
    selected_trend_locations,
    trend_start_date,
    trend_end_date,
)
analysis_bundle["selected_trend_machines"] = selected_trend_machines
analysis_bundle["selected_trend_locations"] = selected_trend_locations
analysis_bundle["theme_mode"] = selected_theme

with st.sidebar:
    st.subheader("Exports")
    st.download_button(
        "Download executive report (PDF)",
        data=_build_simple_pdf_report(_build_executive_report(analysis_bundle, upload_context)),
        file_name="mes_executive_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
    st.download_button(
        "Download executive report (TXT)",
        data=_build_executive_report(analysis_bundle, upload_context).encode("utf-8"),
        file_name="mes_executive_report.txt",
        mime="text/plain",
        use_container_width=True,
    )
    st.download_button(
        "Download root causes and actions workbook",
        data=_build_analysis_workbook(analysis_bundle, upload_context),
        file_name="mes_root_causes_actions.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    st.download_button(
        "Download filtered trend data (CSV)",
        data=_build_filtered_trend_csv(analysis_bundle.get("kpi_trends", {})),
        file_name="mes_filtered_trend_data.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.download_button(
        "Download filtered trend data (XLSX)",
        data=_build_filtered_trend_workbook(analysis_bundle.get("kpi_trends", {})),
        file_name="mes_filtered_trend_data.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

_render_kpi_summary(analysis_bundle)

content_col, chat_col = st.columns([1.55, 1.0], gap="large")

with content_col:
    _render_bottleneck_section(analysis_bundle)
    _render_schedule_risk_section(analysis_bundle)
    _render_confidence_section(analysis_bundle)
    _render_root_cause_section(analysis_bundle)
    _render_actions_section(analysis_bundle)

with chat_col:
    _render_chat_panel(selected_model)

_render_recent_traces()