"""API-backed, historical hotspot recommendations for the dashboard."""
from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.dashboard.components import section_heading, subsection
from src.dashboard.data import FEATURE_DIR, GOLD_DIR
from src.dashboard.forecast_studio import (
    ForecastStudioError,
    build_forecast_request,
    build_historical_comparison,
    call_forecast_api,
    feature_partition_periods,
    forecast_origin_date_bounds,
    validate_forecast_origin,
)
from src.dashboard.geography import (
    NYC_BOROUGHS,
    build_demand_map_data,
)
from src.dashboard.maplibre_component import render_demand_map

NAVY = "#101820"
SLATE = "#1C2935"
TEAL = "#087B66"
AMBER = "#F2B84B"
PAPER = "#F4F6F8"
GRID = "#D6DEE2"


def _rank_percentile(values: pd.Series) -> pd.Series:
    """Return a high-is-good 0..1 within-selection percentile, preserving nulls."""
    valid = values.dropna()
    result = pd.Series(np.nan, index=values.index, dtype="float64")
    if valid.empty:
        return result
    result.loc[valid.index] = 1.0 if len(valid) == 1 else (valid.rank(method="average") - 1) / (len(valid) - 1)
    return result


def rank_hotspots(
    predictions: pd.DataFrame,
    historical: Mapping,
    zone_records: Iterable[dict],
    selected_boroughs: Iterable[str],
) -> pd.DataFrame:
    """Rank API forecasts against same-weekday historical Gold averages.

    Ranking score uses within-selection percentiles: forecast total 40%,
    comparable historical total 15%, absolute uplift 15%, percentage uplift
    15% when the historical baseline is positive, and forecast smoothness 15%.
    Missing history and zero baselines omit unavailable components and
    renormalize each row's remaining weights. Higher smoothness means a lower
    coefficient of variation across the 24 forecast hours.
    """
    required_prediction = {"forecast_timestamp", "pickup_zone_id", "predicted_pickup_count"}
    if not required_prediction.issubset(predictions.columns):
        raise ValueError("Hotspot ranking requires forecast timestamps, taxi zone IDs, and API pickup predictions.")
    if predictions.empty:
        return pd.DataFrame()
    frame = predictions.loc[:, list(required_prediction)].copy()
    frame["forecast_timestamp"] = pd.to_datetime(frame["forecast_timestamp"], errors="coerce")
    frame["pickup_zone_id"] = pd.to_numeric(frame["pickup_zone_id"], errors="coerce")
    frame["predicted_pickup_count"] = pd.to_numeric(frame["predicted_pickup_count"], errors="coerce")
    if frame[["forecast_timestamp", "pickup_zone_id", "predicted_pickup_count"]].isna().any().any():
        raise ValueError("Hotspot predictions contain missing timestamps, zone IDs, or counts.")
    if not np.isfinite(frame["predicted_pickup_count"]).all() or frame["predicted_pickup_count"].lt(0).any():
        raise ValueError("Hotspot API predictions must be finite and nonnegative.")
    if frame["pickup_zone_id"].mod(1).ne(0).any():
        raise ValueError("Hotspot API predictions contain non-integer taxi zone IDs.")
    frame["pickup_zone_id"] = frame["pickup_zone_id"].astype("int64")
    if frame.duplicated(["forecast_timestamp", "pickup_zone_id"]).any():
        raise ValueError("Hotspot API predictions contain duplicate zone-hour rows.")
    counts_per_zone = frame.groupby("pickup_zone_id")["forecast_timestamp"].nunique()
    if not counts_per_zone.eq(24).all():
        raise ValueError("Hotspot ranking requires exactly 24 hourly API predictions per requested zone.")

    selected_boroughs = set(selected_boroughs).intersection(NYC_BOROUGHS)
    lookup = pd.DataFrame(list(zone_records))
    if not {"LocationID", "Zone", "Borough"}.issubset(lookup.columns):
        raise ValueError("The TLC lookup must provide LocationID, Zone, and Borough for recommendations.")
    lookup["LocationID"] = pd.to_numeric(lookup["LocationID"], errors="coerce")
    lookup = lookup.dropna(subset=["LocationID"]).copy()
    lookup["LocationID"] = lookup["LocationID"].astype("int64")
    lookup = lookup.loc[lookup["Borough"].isin(selected_boroughs)].drop_duplicates("LocationID")
    allowed = set(lookup["LocationID"])
    unknown = sorted(set(frame["pickup_zone_id"]).difference(allowed))
    if unknown:
        raise ValueError(f"Predictions contain zone IDs outside the selected NYC boroughs: {unknown[:10]}.")

    peak_rows = frame.sort_values(
        ["pickup_zone_id", "predicted_pickup_count", "forecast_timestamp"],
        ascending=[True, False, True],
    ).drop_duplicates("pickup_zone_id")
    forecast = frame.groupby("pickup_zone_id", as_index=False).agg(
        forecast_total=("predicted_pickup_count", "sum"),
        forecast_hourly_mean=("predicted_pickup_count", "mean"),
        forecast_hourly_std=("predicted_pickup_count", lambda values: values.std(ddof=0)),
        active_forecast_hours=("predicted_pickup_count", lambda values: int(values.gt(0).sum())),
    ).merge(
        peak_rows[["pickup_zone_id", "forecast_timestamp", "predicted_pickup_count"]].rename(
            columns={"forecast_timestamp": "peak_forecast_timestamp", "predicted_pickup_count": "peak_hour_pickups"}
        ), on="pickup_zone_id", validate="one_to_one",
    )
    forecast["forecast_cv"] = np.divide(
        forecast["forecast_hourly_std"], forecast["forecast_hourly_mean"],
        out=np.zeros(len(forecast), dtype="float64"), where=forecast["forecast_hourly_mean"].to_numpy() > 0,
    )
    forecast["consistency_score"] = 1 / (1 + forecast["forecast_cv"])

    history_frame = historical.get("zone_frame", pd.DataFrame()) if isinstance(historical, Mapping) else pd.DataFrame()
    history_available = bool(isinstance(historical, Mapping) and historical.get("available") and not history_frame.empty)
    if history_available:
        required_history = {"pickup_zone_id", "hour", "historical_average_pickups"}
        if not required_history.issubset(history_frame.columns):
            raise ValueError("Historical comparison is missing its per-zone hourly Gold aggregates.")
        historical_totals = history_frame.groupby("pickup_zone_id", as_index=False).agg(
            historical_total=("historical_average_pickups", "sum"),
            historical_hours=("hour", "nunique"),
        )
        historical_totals = historical_totals.loc[historical_totals["historical_hours"].eq(24)].drop(
            columns="historical_hours"
        )
        forecast = forecast.merge(historical_totals, on="pickup_zone_id", how="left", validate="one_to_one")
    else:
        forecast["historical_total"] = np.nan
    forecast = forecast.merge(
        lookup.rename(columns={"LocationID": "pickup_zone_id", "Zone": "zone_name", "Borough": "borough"}),
        on="pickup_zone_id", how="left", validate="many_to_one",
    )
    forecast["absolute_change"] = forecast["forecast_total"] - forecast["historical_total"]
    positive_baseline = forecast["historical_total"].gt(0)
    forecast["percentage_change"] = np.where(
        positive_baseline,
        forecast["absolute_change"] / forecast["historical_total"] * 100,
        np.nan,
    )
    forecast["historical_status"] = np.select(
        [forecast["historical_total"].isna(), forecast["historical_total"].eq(0)],
        ["Unavailable", "Zero baseline; percentage change unavailable"],
        default="Available",
    )

    forecast_score = _rank_percentile(forecast["forecast_total"])
    history_score = _rank_percentile(forecast["historical_total"])
    absolute_score = _rank_percentile(forecast["absolute_change"])
    percentage_score = _rank_percentile(forecast["percentage_change"])
    weights = pd.DataFrame({
        "forecast": 0.40,
        "history": history_score.notna().astype(float) * 0.15,
        "absolute": absolute_score.notna().astype(float) * 0.15,
        "percentage": percentage_score.notna().astype(float) * 0.15,
        "consistency": 0.15,
    }, index=forecast.index)
    weighted = pd.DataFrame({
        "forecast": forecast_score.fillna(0) * weights["forecast"],
        "history": history_score.fillna(0) * weights["history"],
        "absolute": absolute_score.fillna(0) * weights["absolute"],
        "percentage": percentage_score.fillna(0) * weights["percentage"],
        "consistency": forecast["consistency_score"] * weights["consistency"],
    }, index=forecast.index)
    forecast["recommendation_score"] = weighted.sum(axis=1) / weights.sum(axis=1)
    demand_threshold = float(forecast["forecast_total"].quantile(0.75))
    is_high = forecast["forecast_total"].ge(demand_threshold) & forecast["forecast_total"].gt(0)
    is_increasing = forecast["absolute_change"].gt(0)
    forecast["recommendation_type"] = np.select(
        [is_high & is_increasing, is_high, is_increasing, forecast["forecast_total"].le(0)],
        ["High demand · increasing", "High demand", "Increasing demand", "No forecast demand"],
        default="Forecast demand",
    )

    def explain(row: pd.Series) -> str:
        spread = f'{int(row["active_forecast_hours"])} of 24 hours have predicted pickups'
        if pd.isna(row["historical_total"]):
            compare = "Comparable Gold history is unavailable, so demand change is not scored"
        elif row["historical_total"] == 0:
            compare = f'Forecast {row["forecast_total"]:,.1f} vs 0 historical pickups; percentage change is undefined'
        else:
            compare = (
                f'Forecast {row["forecast_total"]:,.1f} vs {row["historical_total"]:,.1f} comparable pickups '
                f'({row["percentage_change"]:+.1f}%)'
            )
        return f'{compare}; {spread}; consistency score {row["consistency_score"]:.2f}.'

    forecast["explanation"] = forecast.apply(explain, axis=1)
    forecast = forecast.sort_values(
        ["recommendation_score", "forecast_total", "pickup_zone_id"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    forecast.insert(0, "rank", np.arange(1, len(forecast) + 1))
    return forecast


def submit_hotspot_recommendations(
    session_state,
    *,
    base_url: str,
    origin: date | datetime | str,
    zone_ids: Iterable[int],
    selected_boroughs: Iterable[str],
    valid_zone_ids: Iterable[int],
    feature_periods: Iterable[tuple[int, int]],
    gold_periods: Iterable[tuple[int, int]],
    zone_records: Iterable[dict],
    gold_dir: Path = GOLD_DIR,
    forecast_call=call_forecast_api,
    comparison_builder=build_historical_comparison,
    now: datetime | None = None,
) -> bool:
    """Run only on explicit submission; failures keep the last success intact."""
    try:
        payload = build_forecast_request(
            origin, zone_ids, valid_zone_ids=valid_zone_ids, available_periods=feature_periods,
        )
        predictions = forecast_call(base_url, payload)
    except ForecastStudioError as exc:
        session_state["hotspot_error"] = str(exc)
        return False
    except Exception:
        session_state["hotspot_error"] = "The hotspot forecast request failed. Check the API service and selected historical origin."
        return False

    try:
        comparison = comparison_builder(
            payload["origin_timestamp"], payload["zone_ids"],
            available_periods=gold_periods, gold_dir=gold_dir,
        )
    except Exception:
        comparison = {
            "available": False,
            "message": "Comparable historical Gold data could not be loaded; demand change is withheld.",
            "frame": pd.DataFrame(), "zone_frame": pd.DataFrame(), "dates": [],
        }
    try:
        recommendations = rank_hotspots(predictions, comparison, zone_records, selected_boroughs)
    except Exception:
        session_state["hotspot_error"] = (
            "The forecast response was received, but its zone recommendation analysis could not be completed. "
            "The previous successful results remain available."
        )
        return False
    timestamp = now or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    session_state["hotspot_result"] = {
        "predictions": predictions,
        "historical": comparison,
        "recommendations": recommendations,
        "origin_timestamp": payload["origin_timestamp"],
        "zone_ids": payload["zone_ids"],
        "boroughs": sorted(set(selected_boroughs).intersection(NYC_BOROUGHS)),
        "model_name": str(predictions["model_name"].iloc[0]),
        "model_version": str(predictions["model_version"].iloc[0]),
        "generated_at": timestamp.astimezone(timezone.utc).isoformat(timespec="seconds"),
    }
    session_state.pop("hotspot_error", None)
    return True


def _style_figure(figure: go.Figure, *, height: int = 360) -> go.Figure:
    figure.update_layout(
        template="plotly_white", height=height, margin=dict(l=18, r=20, t=40, b=22),
        paper_bgcolor=PAPER, plot_bgcolor="#FFFFFF",
        font=dict(family="Aptos, Segoe UI, sans-serif", color=SLATE, size=12),
        title_font=dict(color=NAVY, size=15),
        legend=dict(font=dict(color=SLATE), bgcolor="rgba(255,255,255,0.86)"),
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=SLATE), title_font=dict(color=SLATE))
    figure.update_yaxes(showgrid=True, gridcolor=GRID, zerolinecolor=GRID,
                        tickfont=dict(color=SLATE), title_font=dict(color=SLATE))
    return figure


def _render_profile(st, result: dict, selected_zone_id: int) -> None:
    recommendation = result["recommendations"].loc[
        result["recommendations"]["pickup_zone_id"].eq(int(selected_zone_id))
    ]
    if recommendation.empty:
        st.info("This zone is not part of the displayed successful hotspot response.")
        return
    row = recommendation.iloc[0]
    subsection(st, f'{row["zone_name"]} · {row["borough"]}', f'TLC LocationID {int(selected_zone_id)} · {row["recommendation_type"]}')
    metrics = st.columns(4, gap="medium")
    metrics[0].metric("24-hour forecast", f'{row["forecast_total"]:,.1f}')
    metrics[1].metric(
        "Comparable Gold average",
        "Unavailable" if pd.isna(row["historical_total"]) else f'{row["historical_total"]:,.1f}',
    )
    metrics[2].metric(
        "Absolute change",
        "Unavailable" if pd.isna(row["absolute_change"]) else f'{row["absolute_change"]:+,.1f}',
    )
    metrics[3].metric(
        "Percentage change",
        "Unavailable" if pd.isna(row["percentage_change"]) else f'{row["percentage_change"]:+.1f}%',
    )
    st.caption(
        f'Peak forecast hour: {row["peak_forecast_timestamp"]:%a %d %b · %H:%M} '
        f'({row["peak_hour_pickups"]:,.1f} pickups) · {int(row["active_forecast_hours"])} active forecast hours · '
        f'consistency score {row["consistency_score"]:.2f}.'
    )
    st.write(row["explanation"])
    forecast_zone = result["predictions"].loc[
        result["predictions"]["pickup_zone_id"].eq(int(selected_zone_id))
    ].sort_values("forecast_timestamp")
    figure = go.Figure(go.Scatter(
        x=forecast_zone["forecast_timestamp"], y=forecast_zone["predicted_pickup_count"],
        mode="lines+markers", name="24-hour API forecast",
        line=dict(color=TEAL, width=2.7),
        hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Forecast %{y:,.1f}<extra></extra>",
    ))
    historical = result["historical"].get("zone_frame", pd.DataFrame())
    if result["historical"].get("available") and not historical.empty:
        profile = historical.loc[historical["pickup_zone_id"].eq(int(selected_zone_id))].sort_values("hour")
        if not profile.empty:
            figure.add_trace(go.Scatter(
                x=forecast_zone["forecast_timestamp"],
                y=forecast_zone["forecast_timestamp"].dt.hour.map(
                    profile.set_index("hour")["historical_average_pickups"]
                ),
                mode="lines", name="Comparable Gold hourly average",
                line=dict(color=AMBER, width=2.3, dash="dash"),
                hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Historical average %{y:,.1f}<extra></extra>",
            ))
    figure.update_layout(
        title="Zone forecast vs comparable historical hourly demand",
        xaxis_title="Forecast target timestamp", yaxis_title="Pickup count", hovermode="x unified",
    )
    st.plotly_chart(_style_figure(figure), use_container_width=True, config={"displayModeBar": False})


def render_hotspot_recommendations(
    st,
    *,
    api_url: str,
    api_health: dict,
    zone_records: list[dict],
    boundary_data=None,
    feature_dir: Path = FEATURE_DIR,
    gold_dir: Path = GOLD_DIR,
    gold_availability: dict | None = None,
) -> None:
    """Render a user-triggered recommendation workflow."""
    section_heading(
        st, "RECOMMENDATIONS / 24-HOUR HISTORICAL FORECAST", "Hotspot Recommendations",
        "Rank NYC taxi zones using the registered forecast, comparable Gold demand, and hour-to-hour consistency.",
    )
    st.markdown(
        '<div class="cc-note"><strong>Historical demonstration only</strong><br>'
        'Forecast features and Gold records end in December 2022. Results are not current demand, live tracking, '
        'or driver availability.</div>', unsafe_allow_html=True,
    )
    if not zone_records:
        st.error("The TLC zone lookup is unavailable; hotspot requests cannot be configured safely.")
        return
    feature_periods = feature_partition_periods(feature_dir)
    bounds = forecast_origin_date_bounds(feature_periods)
    if not bounds:
        st.error("No historical feature partitions are available for a forecast origin.")
        return
    lookup = pd.DataFrame(zone_records)
    lookup["LocationID"] = pd.to_numeric(lookup["LocationID"], errors="coerce")
    lookup = lookup.dropna(subset=["LocationID"]).copy()
    lookup["LocationID"] = lookup["LocationID"].astype("int64")
    lookup = lookup.loc[lookup["Borough"].isin(NYC_BOROUGHS)].drop_duplicates("LocationID")
    if lookup.empty:
        st.error("The taxi-zone lookup contains no zones assigned to the five NYC boroughs.")
        return
    borough_options = sorted(lookup["Borough"].unique().tolist())
    subsection(st, "Recommendation inputs", "The request is sent only after you select Generate recommendations.")
    with st.expander("Filter recommendations by borough", expanded=False):
        selected_boroughs = st.multiselect(
            "NYC boroughs", options=borough_options, default=borough_options,
            key="hotspot_boroughs",
        )
    origin_date = st.date_input(
        "Historical forecast origin date", value=bounds[1], min_value=bounds[0], max_value=bounds[1],
        format="YYYY-MM-DD", key="hotspot_origin_date",
    )
    st.caption("Forecast origin is fixed at 23:00. The API returns the following 24 hourly targets.")
    zone_rows = lookup.loc[lookup["Borough"].isin(selected_boroughs)]
    zone_ids = sorted(zone_rows["LocationID"].astype(int).unique().tolist())
    origin_text, origin_error = validate_forecast_origin(origin_date, feature_periods)
    if origin_error:
        st.warning(origin_error)
    if not selected_boroughs:
        st.warning("Select at least one NYC borough to generate hotspot recommendations.")
    elif zone_ids:
        st.caption(f"Zones included in this request: {len(zone_ids)} across {', '.join(selected_boroughs)}.")
    can_submit = bool(origin_text and zone_ids)
    if st.button("Generate recommendations", type="primary", disabled=not can_submit, key="generate_hotspots"):
        with st.spinner("Requesting forecasts and comparing prior same-weekday Gold demand…"):
            submit_hotspot_recommendations(
                st.session_state,
                base_url=api_url,
                origin=origin_date,
                zone_ids=zone_ids,
                selected_boroughs=selected_boroughs,
                valid_zone_ids=lookup["LocationID"].astype(int).tolist(),
                feature_periods=feature_periods,
                gold_periods=tuple((gold_availability or {}).get("periods", ())),
                zone_records=zone_records,
                gold_dir=gold_dir,
            )
    if st.session_state.get("hotspot_error"):
        st.error(st.session_state["hotspot_error"])
    result = st.session_state.get("hotspot_result")
    if result is None:
        st.info("Choose a historical origin and boroughs, then explicitly generate recommendations.")
        if api_health.get("reachable"):
            st.link_button("Open Forecast API docs", f'{api_url.rstrip("/")}/docs')
        return
    if origin_text != result["origin_timestamp"] or sorted(selected_boroughs) != result["boroughs"]:
        st.info("The results below belong to the previous successful origin and borough selection.")
    subsection(
        st, "Ranked zone recommendations",
        f'Last successful API response {result["generated_at"]} · {result["model_name"]} version {result["model_version"]} · '
        f'{len(result["zone_ids"])} requested zones.',
    )
    comparison = result["historical"]
    dates = comparison.get("dates", [])
    if comparison.get("available"):
        st.caption(
            f'Gold baseline: average of {len(dates)} prior {comparison.get("weekday", "same-weekday")} dates '
            f'({dates[0]} through {dates[-1]}); same 24-hour clock period for every selected zone.'
        )
    else:
        st.warning(comparison.get("message", "Comparable historical Gold data is unavailable; demand change is withheld."))

    recommendations = result["recommendations"]
    if recommendations.empty:
        st.info("No valid zone recommendations are available for this response.")
        return
    st.caption(
        "Score weights: 40% forecast demand, 15% historical demand, 15% absolute uplift, "
        "15% percentage uplift where the baseline is positive, and 15% hourly consistency. "
        "Unavailable components are omitted and the remaining weights are renormalized."
    )
    top_rows = recommendations.head(20).copy()
    display = pd.DataFrame({
        "Rank": top_rows["rank"],
        "Zone": top_rows["zone_name"],
        "Borough": top_rows["borough"],
        "Recommendation": top_rows["recommendation_type"],
        "24h forecast": top_rows["forecast_total"].map(lambda value: f"{value:,.1f}"),
        "Gold comparable avg": top_rows["historical_total"].map(
            lambda value: "Unavailable" if pd.isna(value) else f"{value:,.1f}"
        ),
        "Change": top_rows["absolute_change"].map(
            lambda value: "Unavailable" if pd.isna(value) else f"{value:+,.1f}"
        ),
        "Change %": top_rows["percentage_change"].map(
            lambda value: "Unavailable" if pd.isna(value) else f"{value:+.1f}%"
        ),
        "Peak hour": top_rows["peak_forecast_timestamp"].map(lambda value: value.strftime("%d %b %H:%M")),
        "Why recommended": top_rows["explanation"],
    })
    st.dataframe(display, hide_index=True, use_container_width=True)

    if boundary_data is None:
        st.warning("Official taxi-zone polygons are unavailable; ranked comparisons remain available without a map.")
    else:
        boundaries, _, geojson = boundary_data
        selected_zone = st.session_state.get("hotspot_selected_zone")
        if selected_zone not in set(recommendations["pickup_zone_id"].astype(int)):
            selected_zone = int(recommendations.iloc[0]["pickup_zone_id"])
            st.session_state["hotspot_selected_zone"] = selected_zone
        forecast_totals = recommendations[["pickup_zone_id", "forecast_total"]].rename(
            columns={"forecast_total": "pickup_count"}
        )
        map_data, _ = build_demand_map_data(
            boundaries, lookup, forecast_totals, result["zone_ids"],
        )
        map_data["map_status"] = np.where(
            map_data["pickup_count"].notna(), "Forecast estimate", map_data["map_status"],
        )
        st.markdown("**24-hour forecast pickup demand** · amber outlines mark the 10 highest-priority zones.")
        event = render_demand_map(
            st, api_url=api_url, geojson=map_data.to_json(drop_id=True), selected_zone_id=int(selected_zone),
            component_key="cabcast-hotspot-map", value_label="Forecast pickups",
            highlighted_zone_ids=recommendations.head(10)["pickup_zone_id"].astype(int),
        )
        selected_event = event.get("selected_zone") if isinstance(event, dict) else None
        clicked_zone = selected_event.get("id") if isinstance(selected_event, dict) else None
        if clicked_zone != st.session_state.get("hotspot_map_last_clicked"):
            st.session_state["hotspot_map_last_clicked"] = clicked_zone
            if clicked_zone in set(recommendations["pickup_zone_id"].astype(int)):
                st.session_state["hotspot_selected_zone"] = clicked_zone
                st.session_state.pop("hotspot_out_of_scope_zone", None)
                st.rerun()
            elif clicked_zone is None:
                st.session_state.pop("hotspot_out_of_scope_zone", None)
            else:
                st.session_state["hotspot_out_of_scope_zone"] = clicked_zone
        out_of_scope_zone = st.session_state.get("hotspot_out_of_scope_zone")
        if out_of_scope_zone is not None:
            outside = lookup.loc[lookup["LocationID"].eq(int(out_of_scope_zone))]
            if not outside.empty:
                row = outside.iloc[0]
                st.info(
                    f'{row["Zone"]} ({row["Borough"]}) is outside the boroughs in this successful request. '
                    "Include that borough and generate a new recommendation set to compare it."
                )
        available_zone_ids = recommendations["pickup_zone_id"].astype(int).tolist()
        labels = {
            int(row.pickup_zone_id): f'{int(row.pickup_zone_id)} · {row.zone_name} ({row.borough})'
            for row in recommendations.itertuples(index=False)
        }
        profile = st.selectbox(
            "Selected forecast / history profile", options=available_zone_ids,
            index=available_zone_ids.index(int(st.session_state["hotspot_selected_zone"])),
            format_func=lambda zone: labels[int(zone)], key="hotspot_selected_zone",
        )
        _render_profile(st, result, int(profile))
