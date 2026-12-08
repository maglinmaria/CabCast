"""CabCast Streamlit dashboard foundation."""
from __future__ import annotations

if __package__:
    from .bootstrap import ensure_project_root
else:  # Streamlit executes the file as a script with src/dashboard on sys.path.
    from bootstrap import ensure_project_root

ensure_project_root(__file__)

import pandas as pd
import streamlit as st

from src.dashboard.components import section_heading, status_panel, subsection, workspace_header
from src.dashboard.covid_demand_replay import render_covid_demand_replay, replay_feature_drift
from src.dashboard.data_quality_page import render_data_quality_guard, summarize_quarantine_history
from src.dashboard.demand_page import render_demand_intelligence
from src.dashboard.forecast_studio import build_historical_comparison, render_forecast_studio
from src.dashboard.geography import load_taxi_zone_boundaries
from src.dashboard.hotspot_recommendations import render_hotspot_recommendations
from src.dashboard.model_observatory import render_model_observatory
from src.dashboard.data import (
    BASE_DIR,
    DEFAULT_API_URL,
    FINAL_EVALUATION_PATH,
    FEATURE_DIR,
    GOLD_DIR,
    ZONE_BOUNDARY_PATH,
    query_gold_demand_aggregates,
    ZONE_LOOKUP_PATH,
    check_api_health,
    feature_data_availability,
    final_evaluation_summary,
    gold_data_availability,
    registered_model_summary,
    resolve_api_url,
    historical_pickup_total,
    taxi_zone_summary,
)
from src.dashboard.navigation import WORKSPACES, resolve_section
from src.dashboard.styles import apply_global_styles
from src.monitoring.monitoring import DEFAULT_MONITORING_DIR
from src.monitoring.quarantine import DEFAULT_QUARANTINE_DIR, load_quarantine_history
from src.models.champion_challenger import load_governance_history

st.set_page_config(page_title="CabCast | Urban Mobility Intelligence", page_icon=None,
                   layout="wide", initial_sidebar_state="expanded")
apply_global_styles(st)

api_url = resolve_api_url()
api_health = check_api_health(api_url)
availability = feature_data_availability(FEATURE_DIR)
model = registered_model_summary()
zones = taxi_zone_summary(ZONE_LOOKUP_PATH)
evaluation = final_evaluation_summary(FINAL_EVALUATION_PATH)
gold_availability = gold_data_availability(GOLD_DIR)


@st.cache_data(ttl=3600, max_entries=12, show_spinner=False)
def _cached_demand_query(start_date, end_date, hour_range, zone_ids, gold_dir, weekdays=None):
    """Cache compact chart-grain aggregates; every data selection forms the key."""
    return query_gold_demand_aggregates(start_date, end_date, hour_range, zone_ids, gold_dir, weekdays)


@st.cache_data(ttl=3600, max_entries=24, show_spinner=False)
def _cached_forecast_history(origin_timestamp, zone_ids, gold_dir, gold_periods):
    """Cache same-weekday Gold aggregates used by the optional comparison."""
    return build_historical_comparison(
        origin_timestamp, zone_ids, available_periods=gold_periods, gold_dir=gold_dir,
    )


@st.cache_data(ttl=86400, max_entries=2, show_spinner=False)
def _cached_zone_geographies(boundary_path, zone_records, file_signature):
    """Cache validated/projected polygons and their static GeoJSON representation."""
    boundary_frame, diagnostics = load_taxi_zone_boundaries(
        boundary_path, pd.DataFrame(zone_records),
    )
    geojson = boundary_frame.to_json(drop_id=True)
    return boundary_frame, diagnostics, geojson


@st.cache_data(ttl=86400, max_entries=20, show_spinner=False)
def _cached_covid_feature_drift(reference_phase, comparison_phase, zone_ids, feature_dir):
    """Cache bounded historical feature samples and existing PSI/TVD results."""
    return replay_feature_drift(reference_phase, comparison_phase, zone_ids, feature_dir)


@st.cache_data(ttl=86400, max_entries=2, show_spinner=False)
def _cached_historical_pickup_total(gold_dir):
    return historical_pickup_total(GOLD_DIR if gold_dir == str(GOLD_DIR) else gold_dir)


def _latest_governance_decision():
    history = load_governance_history()
    if history:
        latest = history[0]
        action = latest.get("action", "Recorded")
        return f'{action} · {latest.get("timestamp", "")[:10]}'
    reports = sorted((BASE_DIR / "output" / "model_evaluation" / "retraining").glob("comparison_*.json"), reverse=True)
    for path in reports:
        try:
            report = __import__("json").loads(path.read_text(encoding="utf-8"))
            if report.get("decision"):
                return f'{report["decision"]} · {report.get("promotion_status", "review pending")}'
        except (OSError, ValueError):
            continue
    return "No decision recorded"


with st.sidebar:
    st.markdown(
        '<div class="cc-sidebar-brand">'
        '<div class="cc-logo">CAB<span>CAST</span></div>'
        '<div class="cc-sidebar-subtitle">NYC · URBAN MOBILITY INTELLIGENCE</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="cc-nav-label">WORKSPACES</div>', unsafe_allow_html=True)
    nav_icons = {"Overview": "⌂", "Demand Explorer": "◫",
                 "Forecast & Positioning": "↗", "MLOps & Monitoring": "◉"}
    selected = st.radio(
        "Workspace", WORKSPACES,
        format_func=lambda workspace: f'{nav_icons[workspace]}   {workspace}',
        label_visibility="collapsed", key="cabcast_workspace",
    )
    st.markdown('<div class="cc-sidebar-divider"></div><div class="cc-nav-label">DATA WINDOW</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="cc-sidebar-meta">Jan 2019 – Dec 2022</div>'
        '<div class="cc-history-badge">HISTORICAL DATA</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="cc-sidebar-divider"></div>'
        '<div class="cc-sidebar-footer">Streamlit · FastAPI · MLflow</div>',
        unsafe_allow_html=True,
    )

selected = resolve_section(selected)
workspace_header(st, selected, api_status=api_health["status"])
def _historical_notice():
    st.markdown(
        '<div class="cc-note"><strong>Historical operating window</strong><br>'
        'Feature partitions end in December 2022. The dashboard has no live taxi feed; '
        'current demand and live fleet activity are not available.</div>',
        unsafe_allow_html=True,
    )


def _command_center():
    section_heading(st, "OPERATIONS / OVERVIEW", "Overview",
                    "Historical taxi activity, registered forecast readiness, and model governance at a glance.")
    pickup_count = _cached_historical_pickup_total(str(GOLD_DIR))
    q_summary = summarize_quarantine_history(load_quarantine_history(DEFAULT_QUARANTINE_DIR))
    cols = st.columns(5, gap="medium")
    cols[0].metric("Historical pickups", f"{pickup_count:,}" if pickup_count is not None else "Unavailable")
    cols[1].metric("Historical window", f'{gold_availability["first_date"]:%b %Y} – {gold_availability["last_date"]:%b %Y}' if gold_availability.get("available") else "Unavailable")
    cols[2].metric("TLC zones", f'{zones["zone_count"]:,}' if zones["available"] else "Unavailable")
    cols[3].metric(
        "Registered model status",
        f'{model["status"]} · v{model["version"]}' if model["available"] else "Unavailable",
    )
    cols[4].metric("2022 holdout WAPE", f'{evaluation["metrics"]["wape_percent"]:.2f}%' if evaluation.get("available") else "Unavailable")
    if model.get("available"):
        st.caption(f'MLflow registered model: {model["name"]}.')
    st.caption("Archived NYC Yellow Taxi records only; the data window ends December 2022. No live bookings or fleet feed is connected.")
    api_detail = api_health["service"] or api_health["detail"] or "Health endpoint did not confirm service readiness."
    status_label = {"online": "Reachable", "unhealthy": "Unhealthy", "offline": "Unavailable"}[api_health["status"]]
    status_panel(st, "Forecast API · /health", status_label,
                 f'{api_detail} · {api_health["url"]}', tone=None if api_health["status"] == "online" else "warning")
    status_panel(st, "Data quality guard", q_summary["latest_status"],
                 f'{q_summary["total_runs"]} audit runs · {q_summary["rejected_records"]:,} rejected rows',
                 tone="warning" if q_summary["latest_status"] == "QUARANTINED_FILE" else None)
    status_panel(st, "Latest governance", _latest_governance_decision(),
                 "2021 validation comparison; promotions require reviewer approval and rationale.")
    if evaluation.get("available"):
        subsection(st, "Final model evaluation", "Archived untouched 2022 holdout. The methodology and evidence remain in MLOps Observatory.")
        metric_cols = st.columns(3)
        for col, key, label in zip(metric_cols, ("mae", "rmse", "wape_percent"), ("MAE", "RMSE", "WAPE")):
            col.metric(label, f'{evaluation["metrics"][key]:.4f}' + ("%" if key == "wape_percent" else ""))
    _historical_notice()


def _boundary_context():
    boundary_data = None
    boundary_error = None
    if zones["available"] and ZONE_BOUNDARY_PATH.is_file():
        try:
            stat = ZONE_BOUNDARY_PATH.stat()
            signature = (stat.st_size, stat.st_mtime_ns)
            boundary_data = _cached_zone_geographies(
                str(ZONE_BOUNDARY_PATH), zones["zones"], signature,
            )
        except Exception as exc:
            boundary_error = type(exc).__name__
    return boundary_data, boundary_error


def _demand_intelligence():
    boundary_data, boundary_error = _boundary_context()
    view = st.radio("Demand view", ["Taxi demand map", "Historical demand shifts"],
                    horizontal=True, label_visibility="collapsed", key="mobility_view")
    if view == "Taxi demand map":
        render_demand_intelligence(
            st, api_url=api_url, availability=gold_availability,
            zone_records=zones["zones"] if zones["available"] else [],
            gold_dir=GOLD_DIR, cached_query=_cached_demand_query,
            boundary_data=boundary_data, boundary_error=boundary_error,
        )
    else:
        render_covid_demand_replay(st, zone_records=zones["zones"] if zones["available"] else [],
            gold_dir=GOLD_DIR, feature_dir=FEATURE_DIR, evaluation_dir=FINAL_EVALUATION_PATH.parent,
            monitoring_dir=DEFAULT_MONITORING_DIR / "drift", boundary_data=boundary_data,
            cached_gold_query=_cached_demand_query, cached_feature_drift=_cached_covid_feature_drift)


def _forecast_studio():
    render_forecast_studio(
        st,
        api_url=api_url,
        api_health=api_health,
        zone_records=zones["zones"] if zones["available"] else [],
        feature_dir=FEATURE_DIR,
        gold_dir=GOLD_DIR,
        gold_availability=gold_availability,
        cached_history=_cached_forecast_history,
    )


def _forecast_positioning():
    view = st.radio("Forecast view", ["Forecast Studio", "Hotspot positioning"],
                    horizontal=True, label_visibility="collapsed", key="forecast_workspace_view")
    if view == "Forecast Studio":
        _forecast_studio()
        return
    boundary_data, _ = _boundary_context()
    render_hotspot_recommendations(
        st, api_url=api_url, api_health=api_health,
        zone_records=zones["zones"] if zones["available"] else [],
        boundary_data=boundary_data, feature_dir=FEATURE_DIR,
        gold_dir=GOLD_DIR, gold_availability=gold_availability,
    )


def _model_observatory():
    render_model_observatory(
        st,
        model_summary=model,
        evaluation=evaluation,
    )


def _mlops_observatory():
    section_heading(st, "MODEL / GOVERNANCE", "MLOps & Monitoring",
                    "Registry performance, human-controlled promotion, data quality, and historical drift evidence.")
    view = st.radio("MLOps view", ["Registry & governance", "Data Quality Guard", "Historical demand drift"],
                    horizontal=True, label_visibility="collapsed", key="mlops_view")
    if view == "Registry & governance":
        _model_observatory()
    elif view == "Data Quality Guard":
        valid_ids = [int(z["LocationID"]) for z in zones["zones"]] if zones["available"] else None
        render_data_quality_guard(st, feature_dir=FEATURE_DIR, bronze_dir=BASE_DIR / "data" / "bronze",
            quarantine_dir=DEFAULT_QUARANTINE_DIR, valid_zone_ids=valid_ids)
    else:
        boundary_data, _ = _boundary_context()
        render_covid_demand_replay(st, zone_records=zones["zones"] if zones["available"] else [],
            gold_dir=GOLD_DIR, feature_dir=FEATURE_DIR, evaluation_dir=FINAL_EVALUATION_PATH.parent,
            monitoring_dir=DEFAULT_MONITORING_DIR / "drift", boundary_data=boundary_data,
            cached_gold_query=_cached_demand_query,
            cached_feature_drift=_cached_covid_feature_drift)


PAGES = {
    "Overview": _command_center,
    "Demand Explorer": _demand_intelligence,
    "Forecast & Positioning": _forecast_positioning,
    "MLOps & Monitoring": _mlops_observatory,
}
PAGES[resolve_section(selected)]()
