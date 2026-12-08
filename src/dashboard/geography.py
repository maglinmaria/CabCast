"""Official TLC taxi-zone boundary loading and map-data helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shapely import make_valid

NYC_BOROUGHS = frozenset({"Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"})
MAP_CRS = "EPSG:4326"


def _identifier_values(frame: gpd.GeoDataFrame) -> tuple[pd.Series, list[int]]:
    if "LocationID" not in frame.columns:
        raise ValueError("TLC boundary data is missing the LocationID join field.")
    numeric = pd.to_numeric(frame["LocationID"], errors="coerce")
    invalid = numeric.isna() | ~np.isfinite(numeric) | numeric.mod(1).ne(0)
    if invalid.any():
        raise ValueError(f"Boundary data contains invalid LocationID value(s) at rows {frame.index[invalid].tolist()[:10]}.")
    return numeric.astype("int64"), []


def normalize_zone_boundaries(
    source: gpd.GeoDataFrame,
    zone_lookup: pd.DataFrame,
    *,
    target_crs: str = MAP_CRS,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Validate, repair when possible, join TLC labels, and project polygons."""
    required_lookup = {"LocationID", "Borough", "Zone"}
    if not required_lookup.issubset(zone_lookup.columns):
        raise ValueError("TLC lookup must contain LocationID, Borough, and Zone.")
    if "geometry" not in source:
        raise ValueError("TLC boundary file contains no geometry column.")
    if source.crs is None:
        raise ValueError("TLC boundary CRS is missing; refusing to guess polygon coordinates.")
    if source.empty:
        raise ValueError("TLC boundary file contains no features.")

    source = source.copy()
    source["LocationID"], _ = _identifier_values(source)
    duplicate_ids = sorted(source.loc[source.duplicated("LocationID", keep=False), "LocationID"].unique().tolist())
    if duplicate_ids:
        raise ValueError(f"TLC boundary data has duplicate LocationID records: {duplicate_ids[:20]}.")

    missing_geometry = source.geometry.isna() | source.geometry.is_empty
    missing_geometry_ids = source.loc[missing_geometry, "LocationID"].astype(int).tolist()
    source = source.loc[~missing_geometry].copy()
    repaired_ids = []
    invalid_geometry_ids = []
    for index, geometry in source.geometry.items():
        if geometry.is_valid:
            continue
        repaired = make_valid(geometry)
        if repaired is None or repaired.is_empty or not repaired.is_valid:
            invalid_geometry_ids.append(int(source.at[index, "LocationID"]))
            source.at[index, source.geometry.name] = None
        else:
            source.at[index, source.geometry.name] = repaired
            repaired_ids.append(int(source.at[index, "LocationID"]))
    source = source.loc[source.geometry.notna() & ~source.geometry.is_empty & source.geometry.is_valid].copy()

    lookup = zone_lookup.loc[:, ["LocationID", "Borough", "Zone"]].copy()
    lookup["LocationID"] = pd.to_numeric(lookup["LocationID"], errors="coerce")
    lookup = lookup.loc[lookup["LocationID"].notna() & lookup["LocationID"].mod(1).eq(0)].copy()
    lookup["LocationID"] = lookup["LocationID"].astype("int64")
    lookup["Zone"] = lookup["Zone"].replace({"N/A": np.nan}).fillna(
        lookup["LocationID"].map(lambda value: f"Zone {int(value)}")
    )
    lookup["Borough"] = lookup["Borough"].replace({"N/A": "Non-NYC / unassigned"}).fillna("Unassigned")
    lookup.loc[lookup["LocationID"].eq(264), "Zone"] = "Unknown"
    lookup.loc[lookup["LocationID"].eq(265), "Zone"] = "Outside of NYC"
    duplicate_lookup_ids = sorted(
        lookup.loc[lookup.duplicated("LocationID", keep=False), "LocationID"].unique().tolist()
    )
    if duplicate_lookup_ids:
        raise ValueError(f"TLC lookup has duplicate LocationID records: {duplicate_lookup_ids[:20]}.")

    boundary_ids = set(source["LocationID"].astype(int))
    lookup_ids = set(lookup["LocationID"].astype(int))
    unmatched_boundary_ids = sorted(boundary_ids.difference(lookup_ids))
    lookup_without_boundary_ids = sorted(lookup_ids.difference(boundary_ids))
    source = source.rename(columns={"borough": "boundary_borough", "zone": "boundary_zone"})
    joined = source.merge(
        lookup, on="LocationID", how="inner", validate="one_to_one",
    )
    mismatch = []
    if "boundary_borough" in joined.columns:
        mismatch.extend(
            joined.loc[
                joined["boundary_borough"].notna()
                & joined["Borough"].notna()
                & joined["boundary_borough"].astype(str).ne(joined["Borough"].astype(str)),
                "LocationID",
            ].astype(int).tolist()
        )
    if "boundary_zone" in joined.columns:
        mismatch.extend(
            joined.loc[
                joined["boundary_zone"].notna()
                & joined["Zone"].notna()
                & joined["boundary_zone"].astype(str).ne(joined["Zone"].astype(str)),
                "LocationID",
            ].astype(int).tolist()
        )
    joined = joined.to_crs(target_crs)
    diagnostics = {
        "source_crs": str(source.crs),
        "target_crs": str(target_crs),
        "source_feature_count": int(len(source) + len(missing_geometry_ids) + len(invalid_geometry_ids)),
        "valid_joined_feature_count": int(len(joined)),
        "missing_geometry_ids": sorted(missing_geometry_ids),
        "repaired_geometry_ids": sorted(repaired_ids),
        "invalid_geometry_ids": sorted(invalid_geometry_ids),
        "unmatched_boundary_ids": unmatched_boundary_ids,
        "lookup_without_boundary_ids": lookup_without_boundary_ids,
        "attribute_mismatch_ids": sorted(set(mismatch)),
        "excluded_lookup_ids": sorted(set(missing_geometry_ids + invalid_geometry_ids + unmatched_boundary_ids)),
    }
    return joined, diagnostics


def load_taxi_zone_boundaries(
    boundary_path: Path,
    zone_lookup: pd.DataFrame,
    *,
    target_crs: str = MAP_CRS,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Load a TLC ZIP Shapefile or GeoJSON and normalize it for web maps."""
    boundary_path = Path(boundary_path)
    if not boundary_path.is_file():
        raise FileNotFoundError(f"TLC taxi-zone boundaries are missing: {boundary_path}")
    if boundary_path.suffix.lower() == ".zip":
        source_path = f"zip://{boundary_path.resolve().as_posix()}!taxi_zones/taxi_zones.shp"
    else:
        source_path = str(boundary_path)
    source = gpd.read_file(source_path)
    # GeoJSON without a legacy CRS member uses WGS84 by RFC 7946. Do not infer
    # a CRS for other formats such as Shapefile.
    if source.crs is None and boundary_path.suffix.lower() in {".geojson", ".json"}:
        source = source.set_crs(MAP_CRS)
    return normalize_zone_boundaries(source, zone_lookup, target_crs=target_crs)


def build_demand_map_data(
    boundaries: gpd.GeoDataFrame,
    zone_lookup: pd.DataFrame,
    zone_totals: pd.DataFrame,
    scoped_zone_ids: Iterable[int],
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Attach same-filter Gold totals to NYC polygons and classify exclusions."""
    scoped = {int(zone) for zone in scoped_zone_ids}
    boroughs = boundaries["Borough"].astype(str)
    nyc = boundaries.loc[boroughs.isin(NYC_BOROUGHS)].copy()
    if "LocationID" not in nyc.columns:
        raise ValueError("Normalized TLC boundaries must contain LocationID.")
    nyc["LocationID"] = pd.to_numeric(nyc["LocationID"], errors="raise").astype("int64")
    if zone_totals.empty:
        totals = pd.DataFrame(columns=["LocationID", "pickup_count"])
    else:
        totals = zone_totals.loc[:, ["pickup_zone_id", "pickup_count"]].copy()
        totals["pickup_zone_id"] = pd.to_numeric(totals["pickup_zone_id"], errors="coerce")
        totals = totals.dropna(subset=["pickup_zone_id"])
        totals["pickup_zone_id"] = totals["pickup_zone_id"].astype("int64")
        totals = totals.rename(columns={"pickup_zone_id": "LocationID"})
        if totals.duplicated("LocationID").any():
            raise ValueError("Gold map totals contain duplicate LocationID values.")
    nyc = nyc.merge(totals, on="LocationID", how="left", validate="one_to_one")
    nyc["in_filter_scope"] = nyc["LocationID"].isin(scoped)
    nyc["map_status"] = np.select(
        [
            ~nyc["in_filter_scope"],
            nyc["in_filter_scope"] & nyc["pickup_count"].isna(),
            nyc["in_filter_scope"] & nyc["pickup_count"].eq(0),
        ],
        ["Outside current filters", "No Gold records", "Observed zero pickups"],
        default="Observed demand",
    )

    lookup = zone_lookup.loc[:, ["LocationID", "Zone", "Borough"]].copy()
    lookup["LocationID"] = pd.to_numeric(lookup["LocationID"], errors="coerce")
    lookup = lookup.loc[lookup["LocationID"].notna() & lookup["LocationID"].mod(1).eq(0)].copy()
    lookup["LocationID"] = lookup["LocationID"].astype("int64")
    lookup["Zone"] = lookup["Zone"].replace({"N/A": np.nan}).fillna(
        lookup["LocationID"].map(lambda value: f"Zone {int(value)}")
    )
    lookup["Borough"] = lookup["Borough"].replace({"N/A": "Non-NYC / unassigned"}).fillna("Unassigned")
    lookup.loc[lookup["LocationID"].eq(264), "Zone"] = "Unknown"
    lookup.loc[lookup["LocationID"].eq(265), "Zone"] = "Outside of NYC"
    lookup_ids = set(lookup["LocationID"])
    non_spatial_ids = scoped.difference(set(nyc["LocationID"].astype(int)))
    if not non_spatial_ids:
        non_spatial = pd.DataFrame(columns=[
            "LocationID", "Zone", "Borough", "pickup_count", "reason",
        ])
    else:
        non_spatial = lookup.loc[lookup["LocationID"].isin(non_spatial_ids)].copy()
        if zone_totals.empty:
            non_spatial["pickup_count"] = np.nan
        else:
            selected_totals = zone_totals.loc[:, ["pickup_zone_id", "pickup_count"]].rename(
                columns={"pickup_zone_id": "LocationID"},
            )
            non_spatial = non_spatial.merge(selected_totals, on="LocationID", how="left", validate="one_to_one")
        non_spatial["reason"] = np.where(
            non_spatial["Borough"].astype(str).eq("EWR"),
            "EWR is outside the five NYC borough map",
            np.where(
                non_spatial["Borough"].astype(str).isin(NYC_BOROUGHS),
                "No valid official polygon is available for this TLC LocationID",
                "Non-NYC or unassigned TLC location; excluded from borough polygons",
            ),
        )
    # Demand keys that have no TLC reference record are also surfaced explicitly.
    if not zone_totals.empty:
        totals_ids = set(pd.to_numeric(zone_totals["pickup_zone_id"], errors="coerce").dropna().astype(int))
        orphan_ids = sorted(scoped.intersection(totals_ids).difference(lookup_ids))
        if orphan_ids:
            orphan = pd.DataFrame({
                "LocationID": orphan_ids,
                "Zone": [f"LocationID {zone}" for zone in orphan_ids],
                "Borough": ["Unmatched TLC lookup"] * len(orphan_ids),
                "pickup_count": [
                    float(zone_totals.loc[zone_totals["pickup_zone_id"].eq(zone), "pickup_count"].sum())
                    for zone in orphan_ids
                ],
                "reason": ["Gold demand key has no TLC lookup or boundary match"] * len(orphan_ids),
            })
            non_spatial = pd.concat([non_spatial, orphan], ignore_index=True)
    return nyc, non_spatial.reset_index(drop=True)


def make_demand_choropleth(
    map_data: gpd.GeoDataFrame,
    *,
    geojson: str | dict | None = None,
    title: str = "NYC taxi-zone pickups",
    value_label: str = "Pickups",
    observed_label: str = "Observed pickups",
    highlight_zone_ids: Iterable[int] = (),
    selected_zone_id: int | None = None,
    hover_context: str | None = None,
) -> go.Figure:
    """Create a local-projection choropleth with separate no-data geography."""
    feature_collection = (
        json.loads(map_data.to_json(drop_id=True))
        if geojson is None else json.loads(geojson) if isinstance(geojson, str) else geojson
    )
    observed = map_data.loc[map_data["in_filter_scope"] & map_data["pickup_count"].notna()].copy()
    other = map_data.loc[~(map_data["in_filter_scope"] & map_data["pickup_count"].notna())].copy()
    figure = go.Figure()
    if not other.empty:
        figure.add_trace(go.Choropleth(
            geojson=feature_collection,
            locations=other["LocationID"],
            z=np.ones(len(other)),
            featureidkey="properties.LocationID",
            colorscale=[[0, "#D2D9DD"], [1, "#D2D9DD"]],
            showscale=False,
            marker_line_color="#FFFFFF",
            marker_line_width=0.55,
            customdata=np.column_stack([
                other["Zone"].astype(str), other["Borough"].astype(str),
                other["LocationID"].astype(str), other["map_status"].astype(str),
                other["pickup_count"].where(other["pickup_count"].notna(), None),
            ]),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>"
                "LocationID %{customdata[2]}<br>%{customdata[3]}"
                f"<br>{value_label} " + "%{customdata[4]}"
                + (f"<br>{hover_context}" if hover_context else "") + "<extra></extra>"
            ),
            name="Outside filter / no data",
            showlegend=True,
        ))
    if not observed.empty:
        maximum = max(1.0, float(observed["pickup_count"].max()))
        figure.add_trace(go.Choropleth(
            geojson=feature_collection,
            locations=observed["LocationID"],
            z=observed["pickup_count"],
            zmin=0,
            zmax=maximum,
            featureidkey="properties.LocationID",
            colorscale=[[0, "#FFF2D0"], [0.2, "#D5ECE4"], [0.62, "#55AE98"], [1, "#075B4D"]],
            colorbar=dict(title=value_label, thickness=14, len=0.72, outlinewidth=0),
            marker_line_color="#FFFFFF",
            marker_line_width=0.55,
            customdata=np.column_stack([
                observed["Zone"].astype(str), observed["Borough"].astype(str),
                observed["LocationID"].astype(str), observed["map_status"].astype(str),
            ]),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>"
                "LocationID %{customdata[2]}<br>%{customdata[3]}"
                f"<br>{value_label} " + "%{z:,.0f}"
                + (f"<br>{hover_context}" if hover_context else "") + "<extra></extra>"
            ),
            name=observed_label,
            showlegend=True,
        ))
    visible_ids = set(map_data["LocationID"].astype(int))
    highlights = sorted({int(zone) for zone in highlight_zone_ids}.intersection(visible_ids))
    if highlights:
        figure.add_trace(go.Choropleth(
            geojson=feature_collection,
            locations=highlights,
            z=[1] * len(highlights),
            featureidkey="properties.LocationID",
            colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
            showscale=False,
            marker_line_color="#D28B00",
            marker_line_width=2.0,
            hoverinfo="skip",
            name="Recommended zones",
            showlegend=True,
        ))
    if selected_zone_id is not None and int(selected_zone_id) in visible_ids:
        figure.add_trace(go.Choropleth(
            geojson=feature_collection,
            locations=[int(selected_zone_id)],
            z=[1],
            featureidkey="properties.LocationID",
            colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
            showscale=False,
            marker_line_color="#087B66",
            marker_line_width=3.2,
            hoverinfo="skip",
            name="Selected zone",
            showlegend=True,
        ))
    figure.update_layout(
        title=dict(text=title, x=0.015, xanchor="left", font=dict(size=16, color="#101820")),
        height=590,
        margin=dict(l=0, r=0, t=46, b=8),
        paper_bgcolor="#F4F6F8",
        plot_bgcolor="#F4F6F8",
        font=dict(family="Aptos, Segoe UI, sans-serif", color="#1C2935", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=0, x=0.01),
        geo=dict(
            scope="north america", projection_type="mercator", fitbounds="locations",
            visible=False, showcoastlines=False, showland=False, showframe=False,
            bgcolor="#F4F6F8",
        ),
        uirevision="cabcast-nyc-taxi-zones",
        clickmode="event+select",
    )
    return figure


def selected_zone_from_map_event(event: object) -> int | None:
    """Extract one clicked/selected LocationID from Streamlit Plotly event state."""
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, Mapping):
        selection = event.get("selection", event)
    if not isinstance(selection, Mapping):
        return None
    points = selection.get("points", [])
    if not points:
        return None
    point = points[0]
    if not isinstance(point, Mapping):
        return None
    value = point.get("location")
    if value is None and point.get("customdata"):
        value = point["customdata"][2] if len(point["customdata"]) > 2 else None
    try:
        zone_id = int(value)
    except (TypeError, ValueError):
        return None
    return zone_id if zone_id > 0 else None


def apply_map_zone_selection(
    zone_id: int | None,
    scoped_zone_ids: Iterable[int],
    session_state: dict,
) -> bool:
    """Route a changed map selection to the existing zone-profile widget.

    Returns True when the profile widget should rerun with a newly selected
    in-scope zone. Out-of-scope selections are retained for an explanatory UI.
    """
    if zone_id == session_state.get("demand_map_last_clicked_zone"):
        return False
    session_state["demand_map_last_clicked_zone"] = zone_id
    if zone_id is None:
        session_state.pop("demand_map_out_of_scope_zone", None)
        return False
    if int(zone_id) in {int(value) for value in scoped_zone_ids}:
        session_state["demand_map_profile_pending"] = int(zone_id)
        session_state.pop("demand_map_out_of_scope_zone", None)
        return True
    session_state["demand_map_out_of_scope_zone"] = int(zone_id)
    return False
