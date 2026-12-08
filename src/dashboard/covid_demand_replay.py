"""Historical COVID-era demand and feature-drift replay helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.dashboard.components import section_heading, subsection
from src.dashboard.data import (
    FEATURE_DIR,
    FINAL_EVALUATION_PATH,
    GOLD_DIR,
)
from src.dashboard.geography import NYC_BOROUGHS, build_demand_map_data, make_demand_choropleth, selected_zone_from_map_event
from src.monitoring.drift import DATA_DRIFT_FEATURES, detect_data_drift
from src.processing.feature_engineering import FEATURE_COLUMNS

PHASE_YEARS = {
    "Pre-pandemic · 2019": (2019,),
    "Pandemic · 2020": (2020,),
    "Recovery · 2021–2022": (2021, 2022),
}
PHASE_LABELS = tuple(PHASE_YEARS)
WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MAP_COLORS = ("#DCE9E5", "#78B7A6", "#27836F", "#075B4D")
PAPER = "#F4F6F8"
SLATE = "#1C2935"
NAVY = "#101820"
TEAL = "#087B66"
AMBER = "#F2B84B"
GRID = "#D6DEE2"


def period_bounds(phase: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return inclusive calendar dates for a named replay phase."""
    if phase not in PHASE_YEARS:
        raise ValueError(f"Unknown historical demand phase: {phase}")
    years = PHASE_YEARS[phase]
    return pd.Timestamp(years[0], 1, 1), pd.Timestamp(years[-1], 12, 31)


def compare_period_aggregates(
    period_tables: Mapping[str, dict],
    zone_records: Iterable[dict],
    selected_boroughs: Iterable[str],
    reference_phase: str,
) -> dict:
    """Build comparable per-day demand summaries from existing Gold aggregates."""
    if reference_phase not in period_tables:
        raise ValueError("The selected reference period is not included in the loaded Gold results.")
    boroughs = set(selected_boroughs).intersection(NYC_BOROUGHS)
    lookup = pd.DataFrame(list(zone_records))
    required_lookup = {"LocationID", "Borough", "Zone"}
    if not required_lookup.issubset(lookup.columns):
        raise ValueError("Taxi-zone lookup must include LocationID, Borough, and Zone.")
    lookup["LocationID"] = pd.to_numeric(lookup["LocationID"], errors="coerce")
    lookup = lookup.dropna(subset=["LocationID"]).copy()
    lookup["LocationID"] = lookup["LocationID"].astype("int64")
    lookup = lookup.loc[lookup["Borough"].isin(boroughs)].drop_duplicates("LocationID")

    overall_rows, borough_rows, zone_rows = [], [], []
    hourly_rows, weekday_rows = [], []
    period_tables_ordered = {phase: period_tables[phase] for phase in PHASE_LABELS if phase in period_tables}
    for phase, tables in period_tables_ordered.items():
        daily = tables.get("daily", pd.DataFrame()).copy()
        if not daily.empty:
            date_col = "date" if "date" in daily else "pickup_hour"
            count_col = "pickup_count" if "pickup_count" in daily else "pickups"
            daily[date_col] = pd.to_datetime(daily[date_col], errors="coerce")
            daily = daily.dropna(subset=[date_col])
            observed_days = int(daily[date_col].dt.normalize().nunique())
            total = float(pd.to_numeric(daily[count_col], errors="coerce").sum())
        else:
            observed_days, total = 0, np.nan
        overall_rows.append({
            "period": phase,
            "observed_days": observed_days,
            "source_rows": int(tables.get("source_rows", 0)),
            "total_pickups": total,
            "average_daily_pickups": total / observed_days if observed_days else np.nan,
        })
        zone_totals = tables.get("zone_totals", pd.DataFrame()).copy()
        if not zone_totals.empty and observed_days:
            totals = zone_totals.rename(columns={"pickup_zone_id": "LocationID", "pickups": "pickup_count"})
            if "pickup_count" not in totals:
                raise ValueError("Gold zone totals must contain pickup_count.")
            totals["LocationID"] = pd.to_numeric(totals["LocationID"], errors="coerce")
            totals = totals.dropna(subset=["LocationID"]).copy()
            totals["LocationID"] = totals["LocationID"].astype("int64")
            totals = totals.merge(lookup, on="LocationID", how="inner", validate="many_to_one")
            totals["average_daily_pickups"] = pd.to_numeric(totals["pickup_count"], errors="coerce") / observed_days
            totals["period"] = phase
            zone_rows.append(totals[[
                "period", "LocationID", "Zone", "Borough", "average_daily_pickups",
            ]])
            borough_rows.append(totals.groupby(["period", "Borough"], as_index=False)["average_daily_pickups"].sum())

        hourly = tables.get("hourly", pd.DataFrame()).copy()
        if not hourly.empty and observed_days:
            hourly = hourly.rename(columns={"pickups": "pickup_count"})
            hourly["period"] = phase
            hourly["average_daily_pickups"] = pd.to_numeric(hourly["pickup_count"], errors="coerce") / observed_days
            hourly_rows.append(hourly[["period", "hour", "average_daily_pickups"]])

        day_hour = tables.get("day_hour", pd.DataFrame()).copy()
        if not day_hour.empty:
            date_col = "date" if "date" in day_hour else "pickup_hour"
            count_col = "pickup_count" if "pickup_count" in day_hour else "pickups"
            day_hour[date_col] = pd.to_datetime(day_hour[date_col], errors="coerce")
            day_hour = day_hour.dropna(subset=[date_col])
            day_hour["weekday"] = day_hour[date_col].dt.dayofweek
            date_totals = day_hour.groupby(["weekday", date_col], as_index=False)[count_col].sum()
            weekday = date_totals.groupby("weekday", as_index=False)[count_col].mean()
            weekday["period"] = phase
            weekday = weekday.rename(columns={count_col: "average_daily_pickups"})
            weekday_rows.append(weekday[["period", "weekday", "average_daily_pickups"]])

    overall = pd.DataFrame(overall_rows)
    borough = pd.concat(borough_rows, ignore_index=True) if borough_rows else pd.DataFrame(
        columns=["period", "Borough", "average_daily_pickups"]
    )
    zones = pd.concat(zone_rows, ignore_index=True) if zone_rows else pd.DataFrame(
        columns=["period", "LocationID", "Zone", "Borough", "average_daily_pickups"]
    )
    hourly = pd.concat(hourly_rows, ignore_index=True) if hourly_rows else pd.DataFrame(
        columns=["period", "hour", "average_daily_pickups"]
    )
    weekday = pd.concat(weekday_rows, ignore_index=True) if weekday_rows else pd.DataFrame(
        columns=["period", "weekday", "average_daily_pickups"]
    )
    reference_average = overall.loc[overall["period"].eq(reference_phase), "average_daily_pickups"]
    baseline = float(reference_average.iloc[0]) if not reference_average.empty else np.nan
    overall["change_from_reference"] = overall["average_daily_pickups"] - baseline
    overall["percentage_change"] = np.where(
        np.isfinite(baseline) & (baseline > 0),
        overall["change_from_reference"] / baseline * 100,
        np.nan,
    )
    if not borough.empty:
        base = borough.loc[borough["period"].eq(reference_phase), ["Borough", "average_daily_pickups"]].rename(
            columns={"average_daily_pickups": "reference_average"}
        )
        borough = borough.merge(base, on="Borough", how="left", validate="many_to_one")
        borough["change_from_reference"] = borough["average_daily_pickups"] - borough["reference_average"]
        borough["percentage_change"] = np.where(
            borough["reference_average"].gt(0),
            borough["change_from_reference"] / borough["reference_average"] * 100,
            np.nan,
        )
        borough = borough.drop(columns="reference_average")
    if not zones.empty:
        base = zones.loc[zones["period"].eq(reference_phase), ["LocationID", "average_daily_pickups"]].rename(
            columns={"average_daily_pickups": "reference_average"}
        )
        zones = zones.merge(base, on="LocationID", how="left", validate="many_to_one")
        zones["change_from_reference"] = zones["average_daily_pickups"] - zones["reference_average"]
        zones["percentage_change"] = np.where(
            zones["reference_average"].gt(0),
            zones["change_from_reference"] / zones["reference_average"] * 100,
            np.nan,
        )
        zones = zones.drop(columns="reference_average")
    return {
        "overall": overall,
        "borough": borough,
        "zones": zones,
        "hourly": hourly,
        "weekday": weekday,
        "reference_phase": reference_phase,
        "periods": list(period_tables_ordered),
    }


def sample_feature_period(
    feature_dir: Path,
    years: Iterable[int],
    zone_ids: Iterable[int],
    *,
    rows_per_partition: int = 2000,
) -> tuple[pd.DataFrame, dict]:
    """Read deterministic per-partition samples of actual features for drift replay."""
    feature_dir = Path(feature_dir)
    year_set = {int(year) for year in years}
    zones = {int(zone) for zone in zone_ids}
    columns = ["pickup_hour", *DATA_DRIFT_FEATURES]
    available = set(FEATURE_COLUMNS)
    selected_columns = [column for column in columns if column in available]
    selected_columns = list(dict.fromkeys(selected_columns))
    rows, partition_reports = [], []
    source_rows = 0
    missing_columns = sorted(set(columns).difference(available))
    paths = []
    for path in feature_dir.glob("year=*/month=*/part-00000.parquet"):
        try:
            year = int(next(part[5:] for part in path.parts if part.startswith("year=")))
        except (StopIteration, ValueError):
            continue
        if year in year_set:
            paths.append(path)
    for path in sorted(paths):
        try:
            frame = pd.read_parquet(path, columns=selected_columns)
        except Exception as exc:
            partition_reports.append({"path": str(path), "status": "unreadable", "error": type(exc).__name__})
            continue
        if "pickup_zone_id" not in frame:
            missing_columns.append("pickup_zone_id")
            continue
        frame["pickup_zone_id"] = pd.to_numeric(frame["pickup_zone_id"], errors="coerce")
        frame = frame.loc[frame["pickup_zone_id"].isin(zones)].copy()
        count = len(frame)
        source_rows += count
        sample = frame.sample(
            n=min(int(rows_per_partition), count), random_state=20261205,
        ) if count else frame
        rows.append(sample)
        partition_reports.append({"path": str(path), "source_rows": count, "sample_rows": len(sample)})
    result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=selected_columns)
    if "pickup_hour" in result:
        result["pickup_hour"] = pd.to_datetime(result["pickup_hour"], errors="coerce")
    metadata = {
        "years": sorted(year_set),
        "source_partitions": len(paths),
        "readable_partitions": sum("sample_rows" in report for report in partition_reports),
        "source_rows_after_zone_filter": source_rows,
        "sample_rows": len(result),
        "rows_per_partition_limit": int(rows_per_partition),
        "missing_columns": sorted(set(missing_columns)),
        "partition_reports": partition_reports,
        "sampling": "deterministic random_state=20261205 sample within each monthly Parquet partition",
    }
    return result, metadata


def replay_feature_drift(
    reference_phase: str,
    comparison_phase: str,
    zone_ids: Iterable[int],
    feature_dir: Path = FEATURE_DIR,
    *,
    rows_per_partition: int = 2000,
) -> dict:
    """Run the existing PSI/TVD monitor over bounded historical feature samples."""
    reference_years = PHASE_YEARS[reference_phase]
    comparison_years = PHASE_YEARS[comparison_phase]
    reference, reference_meta = sample_feature_period(
        feature_dir, reference_years, zone_ids, rows_per_partition=rows_per_partition,
    )
    comparison, comparison_meta = sample_feature_period(
        feature_dir, comparison_years, zone_ids, rows_per_partition=rows_per_partition,
    )
    report = detect_data_drift(
        reference, comparison, report_dir=None,
    )
    return {
        "reference_phase": reference_phase,
        "comparison_phase": comparison_phase,
        "reference_sample": reference_meta,
        "comparison_sample": comparison_meta,
        "report": report,
    }


def find_matching_saved_drift_report(
    report_dir: Path,
    reference_years: Iterable[int],
    comparison_years: Iterable[int],
) -> dict | None:
    """Find an archived batch drift report spanning the requested year groups."""
    reference_set, comparison_set = set(reference_years), set(comparison_years)
    report_dir = Path(report_dir)
    if not report_dir.is_dir():
        return None
    for path in sorted(report_dir.glob("data_drift_*.json"), reverse=True):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if report.get("monitoring_type") != "feature_data_drift":
            continue
        periods = report.get("comparison_periods") or {}

        def report_years(period: dict) -> set[int]:
            try:
                start = pd.Timestamp(period["start"]).year
                end = pd.Timestamp(period["end"]).year
            except (KeyError, TypeError, ValueError):
                return set()
            return set(range(start, end + 1))

        if report_years(periods.get("reference") or {}) == reference_set and report_years(
            periods.get("comparison") or {}
        ) == comparison_set:
            report["report_path"] = str(path)
            return report
    return None


def load_evaluation_comparison(
    validation_path: Path,
    final_test_path: Path,
) -> pd.DataFrame:
    """Read only actual archived 2021 validation and 2022 final-test metrics."""
    records = []
    for label, path, default_role in (
        ("2021", validation_path, "Validation"),
        ("2022", final_test_path, "Final holdout"),
    ):
        path = Path(path)
        if not path.is_file():
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            # Validation records wrap scores in metrics.overall, while the
            # archived final-test report stores the same scores at overall.
            overall = (report.get("metrics") or {}).get("overall") or report.get("overall") or {}
            metrics = overall["lightgbm"]
            count = int(metrics.get("n", report.get("rows_scored", 0)))
            if count <= 0:
                continue
            records.append({
                "year": label,
                "evaluation_role": default_role,
                "period": report.get("period") or label,
                "rows": count,
                "mae": float(metrics["mae"]),
                "rmse": float(metrics["rmse"]),
                "wape_percent": float(metrics["wape_percent"]),
                "source": str(path),
            })
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return pd.DataFrame(records)


def _style(figure: go.Figure, height: int = 360) -> go.Figure:
    figure.update_layout(
        template="plotly_white", height=height, margin=dict(l=18, r=20, t=42, b=28),
        paper_bgcolor=PAPER, plot_bgcolor="#FFFFFF",
        font=dict(family="Aptos, Segoe UI, sans-serif", color=SLATE, size=12),
        title_font=dict(color=NAVY, size=15),
        legend=dict(font=dict(color=SLATE), bgcolor="rgba(255,255,255,0.84)"),
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=SLATE))
    figure.update_yaxes(showgrid=True, gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=SLATE))
    return figure


def render_covid_demand_replay(
    st,
    *,
    zone_records: list[dict],
    gold_dir: Path = GOLD_DIR,
    feature_dir: Path = FEATURE_DIR,
    evaluation_dir: Path | None = None,
    monitoring_dir: Path | None = None,
    boundary_data=None,
    cached_gold_query=None,
    cached_feature_drift=None,
) -> None:
    """Render a historical, non-live demand-shift and feature-drift replay."""
    from src.monitoring.monitoring import DEFAULT_MONITORING_DIR

    section_heading(
        st, "HISTORICAL REPLAY / 2019–2022", "COVID-19 Demand Drift Replay",
        "Explore actual NYC taxi-demand and engineered-feature changes across pre-pandemic, pandemic, and recovery periods.",
    )
    st.markdown(
        '<div class="cc-note"><strong>Historical analysis only</strong><br>'
        'This replay reads stored Gold and Feature partitions from 2019–2022. It is not live monitoring, '
        'does not imply that drift caused model errors, and does not describe current taxi activity.</div>',
        unsafe_allow_html=True,
    )
    if not zone_records:
        st.error("The TLC taxi-zone lookup is unavailable; borough comparisons cannot be scoped safely.")
        return
    lookup = pd.DataFrame(zone_records)
    lookup["LocationID"] = pd.to_numeric(lookup["LocationID"], errors="coerce")
    lookup = lookup.dropna(subset=["LocationID"]).copy()
    lookup["LocationID"] = lookup["LocationID"].astype("int64")
    lookup = lookup.loc[lookup["Borough"].isin(NYC_BOROUGHS)].drop_duplicates("LocationID")
    if lookup.empty:
        st.error("No five-borough taxi zones are available in the TLC lookup.")
        return

    control_col, period_col = st.columns([1, 1.4], gap="large")
    with control_col:
        selected_boroughs = st.multiselect(
            "NYC boroughs", options=sorted(lookup["Borough"].unique()),
            default=sorted(lookup["Borough"].unique()), key="covid_replay_boroughs",
        )
    with period_col:
        selected_periods = st.multiselect(
            "Historical phases", options=list(PHASE_LABELS), default=list(PHASE_LABELS),
            key="covid_replay_periods",
        )
    if not selected_boroughs:
        st.warning("Select at least one NYC borough.")
        return
    if not selected_periods:
        st.warning("Select one or more historical phases.")
        return
    selected_periods = [phase for phase in PHASE_LABELS if phase in selected_periods]
    if len(selected_periods) > 1:
        reference_phase = st.selectbox(
            "Demand-change reference period", options=selected_periods,
            index=selected_periods.index(PHASE_LABELS[0]) if PHASE_LABELS[0] in selected_periods else 0,
            key="covid_replay_reference_phase",
        )
    else:
        reference_phase = selected_periods[0]
        st.caption(f"Reference period: {reference_phase}")

    selected_zone_ids = tuple(sorted(
        lookup.loc[lookup["Borough"].isin(selected_boroughs), "LocationID"].astype(int).unique()
    ))
    query = cached_gold_query
    if query is None:
        from src.dashboard.data import query_gold_demand_aggregates
        query = query_gold_demand_aggregates
    period_tables = {}
    with st.spinner("Aggregating bounded Gold partitions for selected phases and boroughs…"):
        for phase in selected_periods:
            start, end = period_bounds(phase)
            period_tables[phase] = query(
                start.date().isoformat(), end.date().isoformat(), (0, 23),
                selected_zone_ids, str(gold_dir),
            )
    analysis = compare_period_aggregates(period_tables, zone_records, selected_boroughs, reference_phase)
    overall = analysis["overall"]
    if overall.empty or overall["observed_days"].eq(0).all():
        st.info("No Gold demand rows were found for these selected periods and boroughs.")
        return

    st.caption(
        f"Gold source: {gold_dir} · zone scope: {len(selected_zone_ids)} TLC locations · "
        f"reference: {reference_phase}. Values are normalized by observed dates for periods of different lengths."
    )
    metric_cols = st.columns(len(selected_periods), gap="medium")
    for column, phase in zip(metric_cols, selected_periods):
        row = overall.loc[overall["period"].eq(phase)].iloc[0]
        value = row["average_daily_pickups"]
        reference = overall.loc[overall["period"].eq(reference_phase), "average_daily_pickups"].iloc[0]
        delta = None if phase == reference_phase or not np.isfinite(reference) or reference <= 0 else f'{row["percentage_change"]:+.1f}% vs reference'
        column.metric(phase, "Unavailable" if pd.isna(value) else f"{value:,.0f} avg/day", delta)
        column.caption(f'{int(row["observed_days"]):,} observed days · {int(row["source_rows"]):,} Gold rows')

    subsection(st, "Overall demand by historical phase", "Average daily pickups for the selected boroughs; unequal period lengths are normalized.")
    overall_fig = px.bar(
        overall, x="period", y="average_daily_pickups", color="period",
        color_discrete_sequence=[TEAL, AMBER, "#477A8E"], custom_data=["total_pickups", "observed_days"],
    )
    overall_fig.update_traces(
        hovertemplate="%{x}<br>Average daily pickups %{y:,.0f}<br>Total pickups %{customdata[0]:,.0f}<br>Observed dates %{customdata[1]}<extra></extra>"
    )
    overall_fig.update_layout(showlegend=False, yaxis_title="Average pickups per observed day", xaxis_title=None)
    st.plotly_chart(_style(overall_fig), use_container_width=True, config={"displayModeBar": False})

    borough = analysis["borough"]
    if not borough.empty:
        subsection(st, "Borough demand shift", f"Average daily pickups by borough; change is relative to {reference_phase}.")
        borough_fig = px.bar(
            borough, x="Borough", y="average_daily_pickups", color="period", barmode="group",
            color_discrete_sequence=[TEAL, AMBER, "#477A8E"],
            hover_data={"change_from_reference": ":,.0f", "percentage_change": ":.1f"},
        )
        borough_fig.update_layout(yaxis_title="Average pickups per observed day", xaxis_title=None)
        st.plotly_chart(_style(borough_fig), use_container_width=True, config={"displayModeBar": False})

    zone_data = analysis["zones"]
    if not zone_data.empty:
        subsection(st, "Zone-level differences", f"Pickup averages per observed day, with change from {reference_phase}.")
        comparison_phase = st.selectbox(
            "Zone comparison period",
            options=[phase for phase in selected_periods if phase != reference_phase] or selected_periods,
            key="covid_replay_zone_comparison",
        )
        zone_compare = zone_data.loc[zone_data["period"].eq(comparison_phase)].copy()
        zone_display = zone_compare.rename(columns={
            "LocationID": "Zone ID", "Zone": "Zone name", "Borough": "Borough",
            "average_daily_pickups": "Avg daily pickups", "change_from_reference": "Change vs reference",
            "percentage_change": "Change %",
        })
        increase_tab, decrease_tab = st.tabs(["Largest increases", "Largest decreases"])
        columns = ["Zone ID", "Zone name", "Borough", "Avg daily pickups", "Change vs reference", "Change %"]
        with increase_tab:
            st.dataframe(
                zone_display.sort_values("Change vs reference", ascending=False, na_position="last")[columns].head(25),
                hide_index=True, use_container_width=True,
            )
        with decrease_tab:
            st.dataframe(
                zone_display.sort_values("Change vs reference", ascending=True, na_position="last")[columns].head(25),
                hide_index=True, use_container_width=True,
            )
        st.caption("Missing Gold rows remain blank; they are not treated as zero.")

    pattern_col, weekday_col = st.columns(2, gap="large")
    with pattern_col:
        subsection(st, "Hourly demand pattern", "Average pickups by clock hour across selected boroughs.")
        hourly = analysis["hourly"]
        if not hourly.empty:
            fig = px.line(
                hourly, x="hour", y="average_daily_pickups", color="period", markers=True,
                color_discrete_sequence=[TEAL, AMBER, "#477A8E"],
            )
            fig.update_layout(xaxis_title="Hour of day", yaxis_title="Average daily pickups", hovermode="x unified")
            st.plotly_chart(_style(fig, 330), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Hourly Gold aggregates are unavailable for these selections.")
    with weekday_col:
        subsection(st, "Weekday demand pattern", "Average total pickups per observed weekday.")
        weekday = analysis["weekday"].copy()
        if not weekday.empty:
            weekday["weekday_name"] = weekday["weekday"].map(lambda day: WEEKDAY_NAMES[int(day)])
            fig = px.line(
                weekday, x="weekday_name", y="average_daily_pickups", color="period", markers=True,
                color_discrete_sequence=[TEAL, AMBER, "#477A8E"],
            )
            fig.update_layout(xaxis_title=None, yaxis_title="Average pickups per weekday", hovermode="x unified")
            st.plotly_chart(_style(fig, 330), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Weekday Gold aggregates are unavailable for these selections.")

    if boundary_data is not None and not zone_data.empty:
        boundaries, _, geojson = boundary_data
        map_phase = st.selectbox(
            "Map period", options=selected_periods, index=selected_periods.index(comparison_phase) if "comparison_phase" in locals() and comparison_phase in selected_periods else 0,
            key="covid_replay_map_period",
        )
        map_totals = zone_data.loc[zone_data["period"].eq(map_phase), ["LocationID", "average_daily_pickups"]].rename(
            columns={"LocationID": "pickup_zone_id", "average_daily_pickups": "pickup_count"}
        )
        map_data, _ = build_demand_map_data(boundaries, lookup, map_totals, selected_zone_ids)
        map_data["map_status"] = np.where(map_data["pickup_count"].notna(), "Gold historical average", map_data["map_status"])
        figure = make_demand_choropleth(
            map_data, geojson=geojson,
            title=f"Taxi-zone average daily pickups · {map_phase}",
            value_label="Avg daily pickups", observed_label="Gold historical demand",
        )
        subsection(st, "Geographic demand replay", "Official TLC taxi-zone boundaries; colors show Gold pickups per observed day.")
        event = st.plotly_chart(
            figure, use_container_width=True, config={"displayModeBar": False, "scrollZoom": True},
            key="covid_replay_map", on_select="rerun", selection_mode="points",
        )
        clicked_zone = selected_zone_from_map_event(event)
        if clicked_zone is not None and clicked_zone in set(selected_zone_ids):
            st.session_state["covid_replay_selected_zone"] = clicked_zone
        zone_options = zone_data["LocationID"].astype(int).drop_duplicates().tolist()
        current_zone = st.session_state.get("covid_replay_selected_zone")
        if current_zone not in zone_options:
            current_zone = zone_options[0]
        selected_zone = st.selectbox(
            "Selected zone profile", options=zone_options,
            index=zone_options.index(int(current_zone)),
            format_func=lambda zone_id: (
                f'{int(zone_id)} · {zone_data.loc[zone_data["LocationID"].eq(zone_id), "Zone"].iloc[0]} '
                f'({zone_data.loc[zone_data["LocationID"].eq(zone_id), "Borough"].iloc[0]})'
            ),
            key="covid_replay_selected_zone",
        )
        profile_rows = []
        for phase, tables in period_tables.items():
            number_days = int(overall.loc[overall["period"].eq(phase), "observed_days"].iloc[0])
            profile = tables.get("zone_hourly", pd.DataFrame())
            if not profile.empty and number_days:
                current = profile.loc[profile["pickup_zone_id"].eq(int(selected_zone))].copy()
                if not current.empty:
                    current["period"] = phase
                    current["average_daily_pickups"] = current["pickup_count"] / number_days
                    profile_rows.append(current[["period", "hour", "average_daily_pickups"]])
        if profile_rows:
            profile = pd.concat(profile_rows, ignore_index=True)
            fig = px.line(
                profile, x="hour", y="average_daily_pickups", color="period", markers=True,
                color_discrete_sequence=[TEAL, AMBER, "#477A8E"],
            )
            fig.update_layout(title="Selected zone · hourly demand by phase", xaxis_title="Hour of day",
                              yaxis_title="Average daily pickups")
            st.plotly_chart(_style(fig, 320), use_container_width=True, config={"displayModeBar": False})
    elif boundary_data is None:
        st.warning("Official taxi-zone polygons are not available; period, borough, and zone tables remain available.")

    subsection(st, "Feature drift replay", "Existing PSI/TVD monitor applied to bounded samples of actual engineered features.")
    if len(selected_periods) < 2:
        st.info("Select at least two phases to compare engineered feature distributions.")
    else:
        drift_col, _ = st.columns([1, 1.7], gap="large")
        with drift_col:
            drift_reference = st.selectbox(
                "Feature drift reference", options=selected_periods,
                index=selected_periods.index(reference_phase), key="covid_feature_reference",
            )
            drift_comparison = st.selectbox(
                "Feature drift comparison",
                options=[phase for phase in selected_periods if phase != drift_reference],
                key="covid_feature_comparison",
            )
        if cached_feature_drift:
            replay = cached_feature_drift(drift_reference, drift_comparison, selected_zone_ids, str(feature_dir))
        else:
            replay = replay_feature_drift(
                drift_reference, drift_comparison, selected_zone_ids, feature_dir,
            )
        report = replay["report"]
        drift_frame = pd.DataFrame(report["feature_scores"])
        st.caption(
            f'Sample sizes: {replay["reference_sample"]["sample_rows"]:,} reference rows from '
            f'{replay["reference_sample"]["readable_partitions"]} partitions; '
            f'{replay["comparison_sample"]["sample_rows"]:,} comparison rows from '
            f'{replay["comparison_sample"]["readable_partitions"]} partitions. '
            f'Monitor status: {report["drift_status"]}.'
        )
        matching_report = find_matching_saved_drift_report(
            monitoring_dir or (DEFAULT_MONITORING_DIR / "drift"),
            PHASE_YEARS[drift_reference], PHASE_YEARS[drift_comparison],
        )
        if matching_report:
            st.caption(f'Archived matching monitoring report: {matching_report["report_path"]}.')
        else:
            st.info(
                "No archived drift report matches this period pair. Scores shown here are an on-demand historical replay "
                "using the existing monitor; no report artifact was written."
            )
        st.info(
            "Demand shifts summarize Gold pickup outcomes. Feature drift measures engineered input-distribution changes. "
            "Neither alone confirms model-performance degradation."
        )
        if not drift_frame.empty:
            drift_frame = drift_frame.rename(columns={
                "feature": "Feature", "method": "Method", "score": "Drift score",
                "status": "Status", "reference_rows": "Reference sample rows",
                "comparison_rows": "Comparison sample rows", "warning_threshold": "Warning threshold",
                "drift_threshold": "Drift threshold",
            })
            st.dataframe(
                drift_frame[[
                    column for column in [
                        "Feature", "Method", "Drift score", "Status",
                        "Reference sample rows", "Comparison sample rows",
                        "Warning threshold", "Drift threshold",
                    ] if column in drift_frame
                ]],
                hide_index=True, use_container_width=True,
            )
        if report.get("missing_features"):
            st.warning(f'Feature columns are missing from a selected sample: {report["missing_features"]}.')
        st.caption(
            "The existing monitor labels PSI/TVD scores below 0.10 stable, 0.10–<0.20 warning, "
            "and ≥0.20 drift. These are distribution thresholds, not accuracy thresholds."
        )

    evaluation_dir = Path(evaluation_dir) if evaluation_dir else FINAL_EVALUATION_PATH.parent
    evaluations = load_evaluation_comparison(
        evaluation_dir / "lightgbm_validation_2021.json",
        evaluation_dir / "lightgbm_final_test_2022.json",
    )
    subsection(st, "Archived model evaluations", "Actual evaluation files only · validation and holdout results are not live metrics.")
    if evaluations.empty:
        st.info("No readable 2021 validation or 2022 final-test evaluation reports were found.")
    else:
        st.dataframe(
            evaluations[["year", "evaluation_role", "period", "rows", "mae", "rmse", "wape_percent"]].rename(columns={
                "year": "Year", "evaluation_role": "Split role", "period": "Evaluation period",
                "rows": "Rows", "mae": "MAE", "rmse": "RMSE", "wape_percent": "WAPE %",
            }),
            hide_index=True, use_container_width=True,
        )
        figure = make_subplots(
            rows=1, cols=3, subplot_titles=("MAE · pickups", "RMSE · pickups", "WAPE · percent"),
            horizontal_spacing=0.11,
        )
        for index, (metric, color) in enumerate((
            ("mae", TEAL), ("rmse", AMBER), ("wape_percent", "#477A8E"),
        ), start=1):
            figure.add_trace(go.Bar(
                x=evaluations["year"], y=evaluations[metric], name=metric.upper(),
                marker_color=color, showlegend=False,
            ), row=1, col=index)
            figure.update_xaxes(title_text="Evaluation year", row=1, col=index)
        figure.update_layout(title="Archived LightGBM metrics by evaluation split")
        st.plotly_chart(_style(figure, 340), use_container_width=True, config={"displayModeBar": False})
        st.caption(
            "2021 is a validation report; 2022 is the untouched final test. The splits have different roles, "
            "and the metrics alone do not establish that pandemic demand changes caused model degradation."
        )
