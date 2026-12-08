"""Interactive historical demand analytics, backed by Gold Parquet data."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from src.dashboard.components import section_heading, subsection
from src.dashboard.data import (
    GOLD_DIR,
    demand_trend_series,
    finalize_demand_aggregates,
    query_gold_demand_aggregates,
    validate_demand_selection,
)
from src.dashboard.geography import (
    NYC_BOROUGHS,
    apply_map_zone_selection,
    build_demand_map_data,
)
from src.dashboard.maplibre_component import render_demand_map

WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
NAVY = "#101820"
SLATE = "#1C2935"
TEAL = "#087B66"
AMBER = "#F2B84B"
GRID = "#D6DEE2"
PAPER = "#F4F6F8"


def _style_figure(figure, *, height=330):
    figure.update_layout(
        template="plotly_white", height=height, margin=dict(l=18, r=18, t=36, b=22),
        paper_bgcolor=PAPER, plot_bgcolor="#FFFFFF",
        font=dict(family="Aptos, Segoe UI, sans-serif", color=SLATE, size=12),
        title_font=dict(color=NAVY, size=15),
        legend=dict(font=dict(color=SLATE), bgcolor="rgba(255,255,255,0.82)"),
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=SLATE), title_font=dict(color=SLATE))
    figure.update_yaxes(showgrid=True, gridcolor=GRID, zerolinecolor=GRID,
                        tickfont=dict(color=SLATE), title_font=dict(color=SLATE))
    return figure


def _zone_label(zone_id: int, zone_lookup: pd.DataFrame) -> str:
    row = zone_lookup.loc[zone_lookup["LocationID"].eq(int(zone_id))]
    if row.empty:
        return f"Zone {zone_id}"
    record = row.iloc[0]
    return f'{int(zone_id)} · {record["Zone"]} ({record["Borough"]})'


def _render_map_limitation(st, ranking: pd.DataFrame, selected_zone_id: int | None):
    subsection(st, "NYC taxi-zone demand map", "Official boundary data is unavailable for this session.")
    st.markdown(
        '<div class="cc-panel-warning" style="padding:1.2rem 1.25rem">'
        '<strong style="color:#302718">Map unavailable — official polygons could not be loaded</strong>'
        '<p style="color:#493B20;margin:.55rem 0 0">The TLC LocationID lookup is available, but usable official '
        'GeoJSON or Shapefile boundary data could not be loaded. The dashboard will not draw '
        'approximate shapes or place zones at invented coordinates.</p></div>', unsafe_allow_html=True,
    )
    st.caption("Demand remains available by the exact TLC LocationID. The ranking below is the geographic fallback.")
    subsection(st, "Highest-demand zones", "Top 10 by pickups in the selected dates, hours, boroughs, and zone set.")
    if not ranking.empty:
        top = ranking.head(10).copy()
        selected_rows = ranking.loc[ranking["zone_id"].eq(selected_zone_id)] if selected_zone_id is not None else ranking.iloc[0:0]
        if not selected_rows.empty and selected_zone_id not in set(top["zone_id"]):
            top = pd.concat([top, selected_rows.head(1)], ignore_index=True)
        top = top.sort_values("pickups", ascending=True)
        labels = top.apply(lambda row: f'{row["zone_name"]} · {row["borough"]}', axis=1)
        figure = go.Figure(go.Bar(
            x=top["pickups"], y=labels, orientation="h",
            marker_color=[AMBER if int(row["zone_id"]) == selected_zone_id else TEAL
                          for _, row in top.iterrows()],
            customdata=top[["zone_id", "rank"]],
            hovertemplate="%{y}<br>LocationID %{customdata[0]}<br>Pickups %{x:,}<br>Rank %{customdata[1]}<extra></extra>",
        ))
        figure.update_layout(title="Top 10 + selected zone", xaxis_title="Pickup count", yaxis_title=None)
        st.plotly_chart(_style_figure(figure, height=410), use_container_width=True, config={"displayModeBar": False})
        st.caption("Amber marks the selected zone profile; teal bars are the top demand zones.")
    else:
        st.info("No zone ranking is available for these filters.")


def _render_geographic_demand(
    st,
    *,
    api_url: str,
    boundaries,
    diagnostics: dict,
    geojson: str,
    zone_lookup: pd.DataFrame,
    zone_totals: pd.DataFrame,
    scoped_zone_ids: list[int],
    start_date,
    end_date,
    hour_range,
    selected_zone_id: int | None = None,
) -> None:
    subsection(
        st, "NYC taxi-zone demand map",
        "Official TLC polygons · the color scale uses Gold pickup totals under the same date, hour, borough, and zone filters.",
    )
    map_data, non_spatial = build_demand_map_data(
        boundaries, zone_lookup, zone_totals, scoped_zone_ids,
    )
    title = (
        f"Pickups by NYC taxi zone · {start_date:%d %b %Y}–{end_date:%d %b %Y} · "
        f"hours {hour_range[0]:02d}:00–{hour_range[1]:02d}:00"
    )
    scoped_map = map_data.loc[map_data["in_filter_scope"]]
    observed = scoped_map["pickup_count"].notna()
    map_geojson = map_data.to_json(drop_id=True)
    event = render_demand_map(
        st, api_url=api_url, geojson=map_geojson, selected_zone_id=selected_zone_id,
    )
    st.caption("Blue = lower demand; teal = moderate; yellow/orange = high. Gray marks no observed Gold records. Color scale is logarithmic.")
    st.caption("Historical Gold pickup totals for the selected filters · CARTO Voyager · © CARTO · © OpenStreetMap contributors")
    selection = event.get("selected_zone") if isinstance(event, dict) else None
    clicked_zone = selection.get("id") if isinstance(selection, dict) else None
    if apply_map_zone_selection(clicked_zone, scoped_zone_ids, st.session_state):
        st.rerun()
    out_of_scope_zone = st.session_state.get("demand_map_out_of_scope_zone")
    if out_of_scope_zone is not None:
        st.info(
            f'{_zone_label(int(out_of_scope_zone), zone_lookup)} is outside the current borough/zone filter. '
            "Adjust the filters to include it before its filtered demand profile can be shown."
        )
    selected_row = map_data.loc[map_data["LocationID"].eq(selected_zone_id)]
    if not selected_row.empty:
        selected_row = selected_row.iloc[0]
        st.markdown("### Selected taxi zone")
        st.markdown(f"**{selected_row['Zone']}**  \n{selected_row['Borough']} · TLC {selected_zone_id}")
        count = selected_row["pickup_count"]
        st.metric("Pickups in this period", "No Gold rows" if pd.isna(count) else f"{int(count):,}")
    else:
        st.info("Click a zone to inspect its filtered pickup total.")
    st.metric("Zones with Gold rows", f"{int(observed.sum()):,}")
    st.caption(f'Boundary CRS {diagnostics["source_crs"]} → {diagnostics["target_crs"]}.')
    if diagnostics["repaired_geometry_ids"]:
        st.warning(
            "Invalid source geometries were repaired with make_valid for LocationID(s): "
            + ", ".join(map(str, diagnostics["repaired_geometry_ids"][:20]))
        )
    if diagnostics["invalid_geometry_ids"] or diagnostics["missing_geometry_ids"]:
        st.warning(
            "Boundary records with missing or unrecoverable geometry are excluded and reported: "
            f'missing={diagnostics["missing_geometry_ids"]}, invalid={diagnostics["invalid_geometry_ids"]}.'
        )
    if diagnostics["unmatched_boundary_ids"]:
        st.warning(
            "Official boundary IDs without a TLC lookup match are excluded: "
            + ", ".join(map(str, diagnostics["unmatched_boundary_ids"][:20]))
        )
    if diagnostics["attribute_mismatch_ids"]:
        st.warning(
            "Boundary and lookup labels differ for LocationID(s): "
            + ", ".join(map(str, diagnostics["attribute_mismatch_ids"][:20]))
            + ". Hover labels use the TLC lookup."
        )
    if not non_spatial.empty:
        st.info(
            f'{len(non_spatial)} selected non-map TLC location(s) remain in the demand results. '
            "EWR and non-geographic IDs are not drawn as NYC borough polygons."
        )
        with st.expander("Demand outside NYC borough polygons"):
            st.dataframe(
                non_spatial.rename(columns={
                    "LocationID": "Zone ID", "Zone": "Zone name",
                    "Borough": "Group", "pickup_count": "Pickups",
                    "reason": "Map treatment",
                }),
                hide_index=True, use_container_width=True,
            )
    missing_lookup_ids = diagnostics.get("lookup_without_boundary_ids", [])
    if missing_lookup_ids:
        st.caption(
            "TLC lookup IDs without an official boundary: "
            + ", ".join(map(str, missing_lookup_ids))
            + ". Their selected demand remains available in the ranked results and table."
        )
    st.caption(
        "Five NYC boroughs only. EWR is excluded even though the TLC archive includes its polygon; "
        "Unknown and Outside of NYC lookup IDs have no official polygons and are listed separately when selected."
    )


def render_demand_intelligence(st, *, api_url: str, availability: dict, zone_records: list[dict], gold_dir: Path = GOLD_DIR,
                               cached_query=None, boundary_data=None, boundary_error: str | None = None) -> None:
    """Render filters and demand analysis. Cached query may be supplied by app entrypoint."""
    section_heading(
        st, "ANALYSIS / HISTORICAL NYC YELLOW TAXI", "Demand Explorer",
        "Explore historical pickup demand by period, borough, weekday, hour, and TLC taxi zone.",
    )
    st.markdown(
        '<div class="cc-note"><strong>Historical records only</strong><br>'
        'Source: NYC Yellow Taxi Gold aggregates, January 2019 through December 2022. '
        'This page does not represent current demand or live vehicle activity.</div>',
        unsafe_allow_html=True,
    )
    if not availability.get("periods"):
        st.error("Gold hourly pickup data is not available. Check the configured CABCAST_BASE_DIR.")
        return
    if availability.get("missing_months"):
        st.warning(f"Gold monthly partitions are missing: {availability['missing_months']}. Select dates covered by available months.")
    if not zone_records:
        st.error("The TLC taxi-zone reference lookup is unavailable; borough and zone filters cannot be applied safely.")
        return

    zone_lookup = pd.DataFrame(zone_records)
    zone_lookup["LocationID"] = pd.to_numeric(zone_lookup["LocationID"], errors="coerce")
    zone_lookup = zone_lookup.dropna(subset=["LocationID"]).copy()
    zone_lookup["LocationID"] = zone_lookup["LocationID"].astype("int64")
    zone_lookup["Borough"] = zone_lookup["Borough"].fillna("Unassigned")
    zone_lookup["Zone"] = zone_lookup["Zone"].fillna("Unnamed TLC zone")
    borough_names = sorted(zone_lookup["Borough"].unique().tolist())
    first_date, last_date = availability["first_date"], availability["last_date"]
    default_end = last_date
    default_start = max(first_date, default_end - timedelta(days=6))

    with st.expander("Filters", expanded=False):
        subsection(st, "Analysis filters", "Map values and rankings use actual Gold pickup counts joined to TLC LocationIDs.")
        preset = st.selectbox("Historical period", ["Custom dates", "All history", "Pre-pandemic · 2019", "Pandemic · 2020", "Recovery · 2021–2022"], key="demand_period_preset")
        preset_ranges = {
            "All history": (first_date, last_date),
            "Pre-pandemic · 2019": (max(first_date, pd.Timestamp("2019-01-01").date()), min(last_date, pd.Timestamp("2019-12-31").date())),
            "Pandemic · 2020": (max(first_date, pd.Timestamp("2020-01-01").date()), min(last_date, pd.Timestamp("2020-12-31").date())),
            "Recovery · 2021–2022": (max(first_date, pd.Timestamp("2021-01-01").date()), last_date),
        }
        date_col, hour_col, focus_col = st.columns([1.4, 1, 0.75], gap="medium")
        with date_col:
            if preset == "Custom dates":
                selected_dates = st.date_input("Historical date range", value=(default_start, default_end),
                    min_value=first_date, max_value=last_date, format="YYYY-MM-DD", key="demand_date_range")
            else:
                selected_dates = preset_ranges[preset]
                st.caption(f"Selected dates: {selected_dates[0]} – {selected_dates[1]}")
        with hour_col:
            hour_range = st.slider("Hour range", min_value=0, max_value=23, value=(0, 23), step=1,
                                   format="%d:00", key="demand_hour_range")
        focus_options = list(range(int(hour_range[0]), int(hour_range[1]) + 1))
        with focus_col:
            focus_hour = st.select_slider("Highlight hour", options=focus_options,
                                          value=focus_options[len(focus_options) // 2],
                                          format_func=lambda hour: f"{hour:02d}:00", key="demand_focus_hour")

        weekday_names = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
        weekday_choice = st.multiselect("Days of week", weekday_names, default=list(weekday_names), key="demand_weekdays")
        selected_weekdays = tuple(weekday_names.index(name) for name in weekday_choice)
        borough_col, zone_col, profile_col = st.columns([1, 1.5, 1.25], gap="medium")
        with borough_col:
            selected_boroughs = st.multiselect("Borough / zone group", borough_names,
                                               default=borough_names, key="demand_boroughs")
        borough_zones = zone_lookup.loc[zone_lookup["Borough"].isin(selected_boroughs)]
        borough_zone_ids = borough_zones["LocationID"].astype(int).tolist()
        zone_labels = {int(row.LocationID): f"{int(row.LocationID)} · {row.Zone} ({row.Borough})"
                       for row in borough_zones.itertuples(index=False)}
        with zone_col:
            selected_zone_filter = st.multiselect(
                "Compare zones · empty means all selected borough zones",
                options=borough_zone_ids, default=[], format_func=lambda zone: zone_labels[int(zone)],
                key="demand_zone_comparison",
            )
        selected_zone_filter = [int(zone) for zone in selected_zone_filter if int(zone) in set(borough_zone_ids)]
        active_zone_ids = [int(zone) for zone in (selected_zone_filter or borough_zone_ids)]
        spatial_zone_ids = set(zone_lookup.loc[
            zone_lookup["Borough"].isin(NYC_BOROUGHS), "LocationID"
        ].astype(int))
        preferred_profile = next((zone for zone in active_zone_ids if zone in spatial_zone_ids),
                                 active_zone_ids[0] if active_zone_ids else None)
        pending_profile = st.session_state.pop("demand_map_profile_pending", None)
        if pending_profile in active_zone_ids:
            st.session_state["demand_profile_zone"] = int(pending_profile)
        current_profile = st.session_state.get("demand_profile_zone")
        if active_zone_ids and (current_profile not in active_zone_ids or
                                (current_profile not in spatial_zone_ids and
                                 bool(spatial_zone_ids.intersection(active_zone_ids)))):
            st.session_state["demand_profile_zone"] = preferred_profile
        with profile_col:
            profile_zone = st.selectbox(
                "Selected zone profile", options=active_zone_ids,
                format_func=lambda zone: zone_labels.get(int(zone), f"Zone {zone}"),
                key="demand_profile_zone",
            ) if active_zone_ids else None


    if not selected_boroughs:
        st.warning("Select at least one borough or zone group to continue.")
        return
    if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
        st.info("Choose both a start and end date.")
        return
    start_date, end_date = selected_dates
    if not active_zone_ids:
        st.warning("The selected boroughs contain no selectable TLC zones.")
        return
    is_valid, validation_message = validate_demand_selection(
        start_date, end_date, hour_range, active_zone_ids,
        availability["periods"], zone_lookup["LocationID"].astype(int).tolist(),
    )
    if not is_valid:
        st.warning(validation_message)
        return

    query = cached_query or query_gold_demand_aggregates
    with st.spinner("Reading the selected Gold date and zone partitions…"):
        tables = query(
            start_date.isoformat(), end_date.isoformat(), tuple(hour_range),
            tuple(active_zone_ids), str(gold_dir), selected_weekdays,
        )
        analytics = finalize_demand_aggregates(tables, zone_lookup, int(profile_zone))
    if analytics.get("empty"):
        st.info("No pickup records match the selected dates, hours, boroughs, and zones.")
        return
    if analytics["unmapped_zone_ids"]:
        st.warning(f"Some source rows have no TLC lookup match and were excluded: {analytics['unmapped_zone_ids'][:10]}")

    st.caption(
        f'Selected period: {start_date:%d %b %Y} — {end_date:%d %b %Y} · '
        f'Hours: {hour_range[0]:02d}:00–{hour_range[1]:02d}:00 · '
        f'Boroughs: {", ".join(selected_boroughs)} · '
        f'Zones: {len(active_zone_ids)} · Source rows: {analytics["source_rows"]:,}'
    )
    if boundary_data is not None:
        boundary_frame, boundary_diagnostics, boundary_geojson = boundary_data
        _render_geographic_demand(
            st,
            api_url=api_url,
            boundaries=boundary_frame,
            diagnostics=boundary_diagnostics,
            geojson=boundary_geojson,
            zone_lookup=zone_lookup,
            zone_totals=tables["zone_totals"],
            scoped_zone_ids=active_zone_ids,
            start_date=start_date,
            end_date=end_date,
            hour_range=hour_range,
            selected_zone_id=int(profile_zone),
        )
    else:
        if boundary_error:
            st.warning(f"Official taxi-zone polygons could not be loaded ({boundary_error}). The existing zone ranking remains available.")
        _render_map_limitation(st, analytics["ranking"], profile_zone)

    totals = st.columns(3, gap="large")
    with totals[0]:
        st.metric("Pickups in selected window", f'{analytics["total_pickups"]:,}')
    with totals[1]:
        st.metric("Zones included", f'{analytics["zone_count"]:,}')
    with totals[2]:
        st.metric("Observed dates", f'{analytics["observed_dates"]:,}')

    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)

    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        subsection(st, "Hourly demand profile", "Total pickups by hour across the selected dates and zones.")
        hourly = analytics["hourly"].copy()
        hourly["label"] = hourly["hour"].map(lambda hour: f"{int(hour):02d}:00")
        hourly["color"] = hourly["hour"].eq(int(focus_hour)).map({True: AMBER, False: TEAL})
        figure = go.Figure(go.Bar(
            x=hourly["label"], y=hourly["pickups"], marker_color=hourly["color"],
            hovertemplate="Hour %{x}<br>Pickups %{y:,}<extra></extra>",
        ))
        figure.update_layout(title="Pickup volume by hour", xaxis_title="Hour of day", yaxis_title="Pickup count")
        st.plotly_chart(_style_figure(figure), use_container_width=True, config={"displayModeBar": False})
    with chart_right:
        subsection(st, "Weekly demand pattern", "Average daily pickups by weekday, normalized across observed dates.")
        weekly = analytics["weekly"].copy()
        weekly["weekday"] = weekly["day_of_week"].map(lambda day: WEEKDAY_NAMES[int(day)])
        figure = go.Figure(go.Bar(
            x=weekly["weekday"], y=weekly["average_pickups"], marker_color=TEAL,
            customdata=weekly["observed_dates"],
            hovertemplate="%{x}<br>Average pickups %{y:,.0f}<br>Observed dates %{customdata}<extra></extra>",
        ))
        figure.update_layout(title="Average pickups per observed weekday", xaxis_title="Day of week", yaxis_title="Average pickups")
        st.plotly_chart(_style_figure(figure), use_container_width=True, config={"displayModeBar": False})

    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    subsection(st, "Demand heatmap", "Average pickups for each weekday-hour cell across the selected dates.")
    heatmap = analytics["heatmap"].pivot(index="day_of_week", columns="hour", values="average_pickups_per_date")
    visible_hours = list(range(int(hour_range[0]), int(hour_range[1]) + 1))
    heatmap = heatmap.reindex(index=range(7), columns=visible_hours)
    figure = go.Figure(go.Heatmap(
        z=heatmap.to_numpy(), x=[f"{hour:02d}:00" for hour in heatmap.columns],
        y=[WEEKDAY_NAMES[day] for day in heatmap.index], colorscale=[[0, "#EEF3F5"], [.55, "#28D7B0"], [1, AMBER]],
        colorbar=dict(title="Avg pickups"),
        hovertemplate="%{y} · %{x}<br>Average pickups %{z:,.1f}<extra></extra>",
    ))
    figure.update_layout(title="Weekday × hour pickup intensity", xaxis_title="Hour of day", yaxis_title="Day of week")
    st.plotly_chart(_style_figure(figure, height=390), use_container_width=True, config={"displayModeBar": False})

    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    trend_col, profile_col = st.columns([1, 1], gap="large")
    with trend_col:
        trend, grain = demand_trend_series(analytics["daily"], start_date, end_date)
        if grain == "monthly":
            subsection(st, "Historical demand trend", "Monthly totals; partial boundary months show observed-date coverage.")
            figure = go.Figure(go.Scatter(
                x=trend["period"], y=trend["pickups"], mode="lines+markers",
                customdata=trend[["observed_dates", "expected_dates"]],
                line=dict(color=TEAL, width=2.5), marker=dict(color=TEAL, size=7),
                hovertemplate="%{x|%b %Y}<br>Pickups %{y:,}<br>Observed dates %{customdata[0]} of %{customdata[1]}<extra></extra>",
            ))
            figure.update_layout(title="Monthly pickups in selected period", xaxis_title="Month", yaxis_title="Pickup count")
        else:
            subsection(st, "Historical demand trend", "Daily totals within the exact selected period and hour window.")
            figure = px.line(trend, x="period", y="pickups", markers=True,
                             labels={"period": "Date", "pickups": "Pickup count"}, title="Daily pickups")
            figure.update_traces(line_color=TEAL, marker_color=TEAL,
                                 customdata=trend[["observed_dates", "expected_dates"]],
                                 hovertemplate="%{x|%d %b %Y}<br>Pickups %{y:,}<br>Observed date %{customdata[0]} of %{customdata[1]}<extra></extra>")
            figure.update_layout(yaxis_title="Pickup count", xaxis_title="Date")
        st.plotly_chart(_style_figure(figure), use_container_width=True, config={"displayModeBar": False})
    with profile_col:
        profile = analytics["selected_zone"]
        subsection(st, "Selected zone profile", "Zone hourly average compared with the selected-area average per zone.")
        if profile is None:
            st.info("The selected zone has no records in this period.")
        else:
            st.markdown(f'**{profile["zone_name"]}** · {profile["borough"]} · TLC LocationID {profile["zone_id"]}')
            st.caption(f'Period pickups: {profile["pickups"]:,} · Rank in selected zone set: {profile["rank"]} of {len(analytics["ranking"])}')
            profile_hourly = analytics["profile_hourly"].copy()
            if not profile_hourly.empty:
                busiest = profile_hourly.loc[profile_hourly["zone_average_pickups"].idxmax()]
                zone_metrics = st.columns(2)
                zone_metrics[0].metric("Average hourly pickups", f'{profile["pickups"] / max(1, analytics["observed_dates"] * len(visible_hours)):,.1f}')
                zone_metrics[1].metric("Busiest hour", f'{int(busiest["hour"]):02d}:00')
            profile_hourly["hour_label"] = profile_hourly["hour"].map(lambda hour: f"{int(hour):02d}:00")
            figure = go.Figure()
            figure.add_trace(go.Scatter(
                x=profile_hourly["hour_label"], y=profile_hourly["zone_average_pickups"],
                mode="lines+markers", name=f'Zone {profile["zone_id"]}', line=dict(color=TEAL, width=2.5),
                hovertemplate="%{x}<br>Zone avg %{y:,.1f}<extra></extra>",
            ))
            figure.add_trace(go.Scatter(
                x=profile_hourly["hour_label"], y=profile_hourly["area_average_per_zone"],
                mode="lines", name="Selected-area average per zone", line=dict(color=SLATE, dash="dot", width=2),
                hovertemplate="%{x}<br>Area avg / zone %{y:,.1f}<extra></extra>",
            ))
            figure.update_layout(title="Zone vs selected-area hourly average", xaxis_title="Hour of day", yaxis_title="Average pickups")
            st.plotly_chart(_style_figure(figure), use_container_width=True, config={"displayModeBar": False})
            zone_trend, zone_grain = demand_trend_series(
                analytics["selected_zone_daily"], start_date, end_date,
            )
            subsection(st, "Selected-zone historical trend", "Daily totals for short windows; monthly totals for longer windows.")
            trend_fig = go.Figure(go.Scatter(
                x=zone_trend["period"], y=zone_trend["pickups"], mode="lines+markers",
                line=dict(color=AMBER, width=2.5), marker=dict(color=AMBER, size=6),
                hovertemplate="%{x}<br>Pickups %{y:,}<extra></extra>",
            ))
            trend_fig.update_layout(title=f'{profile["zone_name"]} · {zone_grain} pickup trend',
                                    xaxis_title="Historical period", yaxis_title="Pickup count")
            st.plotly_chart(_style_figure(trend_fig, height=300), use_container_width=True,
                            config={"displayModeBar": False})

    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    subsection(st, "Top 10 pickup zones", "The ranking shares the map's selected date, weekday, hour, and borough filters. Select a zone in the profile selector above to highlight it on the map.")
    top = analytics["ranking"].head(10)
    top_table = top[["rank", "zone_name", "borough", "pickups", "zone_id"]].rename(columns={
        "rank": "Rank", "zone_name": "Taxi zone", "borough": "Borough", "pickups": "Pickups", "zone_id": "TLC ID",
    })
    table_event = st.dataframe(top_table, hide_index=True, use_container_width=True,
                               on_select="rerun", selection_mode="single-row", key="demand_top_zone_table")
    selected_rows = getattr(getattr(table_event, "selection", None), "rows", [])
    if selected_rows:
        chosen_zone = int(top_table.iloc[int(selected_rows[0])]["zone_id"])
        if chosen_zone in active_zone_ids and chosen_zone != int(profile_zone):
            st.session_state["demand_profile_zone"] = chosen_zone
            st.rerun()
    subsection(st, "Borough demand comparison", "Aggregated from the same filtered hourly-zone records.")
    borough_frame = analytics["ranking"].groupby("borough", as_index=False)["pickups"].sum().sort_values("pickups", ascending=False)
    borough_fig = go.Figure(go.Bar(x=borough_frame["borough"], y=borough_frame["pickups"], marker_color=TEAL,
        hovertemplate="%{x}<br>Pickups %{y:,}<extra></extra>"))
    borough_fig.update_layout(title="Historical pickups by borough", xaxis_title=None, yaxis_title="Pickup count")
    st.plotly_chart(_style_figure(borough_fig, height=300), use_container_width=True, config={"displayModeBar": False})
    day_counts = analytics["daily"].copy()
    day_counts["day_type"] = day_counts["day_of_week"].lt(5).map({True: "Weekday", False: "Weekend"})
    day_type = day_counts.groupby("day_type", as_index=False).agg(
        average_daily_pickups=("pickups", "mean"), observed_dates=("date", "nunique"),
    )
    subsection(st, "Weekday vs weekend", "Average daily pickups normalized by observed dates in each group.")
    day_fig = go.Figure(go.Bar(x=day_type["day_type"], y=day_type["average_daily_pickups"],
        marker_color=[TEAL if label == "Weekday" else AMBER for label in day_type["day_type"]],
        customdata=day_type["observed_dates"],
        hovertemplate="%{x}<br>Avg daily pickups %{y:,.0f}<br>Observed dates %{customdata}<extra></extra>"))
    day_fig.update_layout(title="Average daily pickups by day type", xaxis_title=None, yaxis_title="Average daily pickups")
    st.plotly_chart(_style_figure(day_fig, height=280), use_container_width=True, config={"displayModeBar": False})

    with st.expander("Data details"):
        st.write({
            "source": str(Path(gold_dir)), "schema": ["pickup_hour", "pickup_zone_id", "pickup_count"],
            "period": {"start": start_date.isoformat(), "end": end_date.isoformat()},
            "hours_included": list(range(int(hour_range[0]), int(hour_range[1]) + 1)),
            "boroughs": selected_boroughs, "zone_ids": active_zone_ids,
            "selected_profile_zone": int(profile_zone),
            "aggregation": "sum of Gold pickup_count; weekly and heatmap values are normalized per observed date",
        })
