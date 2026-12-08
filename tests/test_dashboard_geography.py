from __future__ import annotations

import json

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

from src.dashboard.data import query_gold_demand_aggregates
from src.dashboard.geography import (
    apply_map_zone_selection,
    build_demand_map_data,
    load_taxi_zone_boundaries,
    make_demand_choropleth,
    normalize_zone_boundaries,
    selected_zone_from_map_event,
)


@pytest.fixture
def lookup():
    return pd.DataFrame({
        "LocationID": [1, 10, 20, 264, 265],
        "Borough": ["EWR", "Manhattan", "Queens", "Unknown", "N/A"],
        "Zone": ["Newark Airport", "Alpha", "Beta", "N/A", "Outside of NYC"],
    })


@pytest.fixture
def boundary_frame(lookup):
    source = gpd.GeoDataFrame(
        {
            "LocationID": [1, 10, 20],
            "borough": ["EWR", "Manhattan", "Queens"],
            "zone": ["Newark Airport", "Alpha", "Beta"],
        },
        geometry=[box(-74.2, 40.6, -74.1, 40.7), box(-74.01, 40.7, -73.99, 40.72),
                  box(-73.9, 40.7, -73.88, 40.72)],
        crs="EPSG:4326",
    )
    return normalize_zone_boundaries(source, lookup)[0]


def test_geojson_loading_join_key_and_default_rfc7946_crs(tmp_path, lookup):
    fixture = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature", "properties": {"LocationID": 10},
            "geometry": {"type": "Polygon", "coordinates": [[
                [-74.01, 40.7], [-73.99, 40.7], [-73.99, 40.72],
                [-74.01, 40.72], [-74.01, 40.7],
            ]]},
        }],
    }
    path = tmp_path / "zones.geojson"
    path.write_text(json.dumps(fixture), encoding="utf-8")

    result, diagnostics = load_taxi_zone_boundaries(path, lookup)

    assert result.crs.to_epsg() == 4326
    assert result.LocationID.tolist() == [10]
    assert result.Zone.tolist() == ["Alpha"]
    assert diagnostics["lookup_without_boundary_ids"] == [1, 20, 264, 265]


def test_projected_crs_conversion_invalid_and_missing_geometry_are_reported(lookup):
    # This shape is expressed in EPSG:2263 feet and has a bow-tie polygon that
    # make_valid can repair; the null geometry is excluded and diagnosed.
    projected = gpd.GeoDataFrame(
        {"LocationID": [10, 20], "geometry": [
            Polygon([(987000, 210000), (987100, 210100), (987000, 210100),
                     (987100, 210000), (987000, 210000)]), None,
        ]},
        crs="EPSG:2263",
    )

    normalized, diagnostics = normalize_zone_boundaries(projected, lookup)

    assert normalized.crs.to_epsg() == 4326
    assert normalized.LocationID.tolist() == [10]
    assert normalized.geometry.is_valid.all()
    assert diagnostics["source_crs"] == "EPSG:2263"
    assert diagnostics["repaired_geometry_ids"] == [10]
    assert diagnostics["missing_geometry_ids"] == [20]


def test_missing_crs_and_duplicate_location_ids_fail_explicitly(lookup, boundary_frame):
    with pytest.raises(ValueError, match="CRS is missing"):
        normalize_zone_boundaries(boundary_frame.set_crs(None, allow_override=True), lookup)
    duplicates = pd.concat([boundary_frame, boundary_frame.iloc[[1]]], ignore_index=True)
    duplicates = gpd.GeoDataFrame(duplicates, geometry="geometry", crs="EPSG:4326")
    with pytest.raises(ValueError, match="duplicate LocationID"):
        normalize_zone_boundaries(duplicates, lookup)


def test_boundary_without_lookup_and_lookup_zone_without_boundary_are_reported(lookup):
    source = gpd.GeoDataFrame(
        {"LocationID": [10, 99]},
        geometry=[box(-74.01, 40.7, -73.99, 40.72), box(-73.9, 40.7, -73.88, 40.72)],
        crs="EPSG:4326",
    )

    normalized, diagnostics = normalize_zone_boundaries(source, lookup)

    assert normalized.LocationID.tolist() == [10]
    assert diagnostics["unmatched_boundary_ids"] == [99]
    assert 265 in diagnostics["lookup_without_boundary_ids"]


def test_map_uses_filtered_gold_totals_and_keeps_zero_distinct_from_missing(tmp_path, lookup, boundary_frame):
    source = pd.DataFrame({
        "pickup_hour": pd.to_datetime([
            "2022-01-03 00:00", "2022-01-03 01:00", "2022-01-03 02:00",
            "2022-01-03 00:00", "2022-01-03 01:00",
        ]),
        "pickup_zone_id": [10, 10, 10, 20, 20],
        "pickup_count": [4, 7, 80, 0, 0],
    })
    partition = tmp_path / "year=2022" / "month=01" / "part-00000.parquet"
    partition.parent.mkdir(parents=True)
    source.to_parquet(partition, index=False)
    tables = query_gold_demand_aggregates(
        "2022-01-03", "2022-01-03", (0, 1), [10, 20], tmp_path,
    )

    mapped, non_spatial = build_demand_map_data(boundary_frame, lookup, tables["zone_totals"], [10, 20, 264, 265])
    mapped = mapped.set_index("LocationID")

    assert mapped.loc[10, "pickup_count"] == 11
    assert mapped.loc[20, "pickup_count"] == 0
    assert mapped.loc[20, "map_status"] == "Observed zero pickups"
    assert mapped.loc[10, "map_status"] == "Observed demand"
    assert set(non_spatial.LocationID) == {264, 265}
    assert non_spatial.set_index("LocationID").loc[264, "Zone"] == "Unknown"
    assert non_spatial.set_index("LocationID").loc[265, "Zone"] == "Outside of NYC"
    assert 1 not in set(mapped.index)  # EWR is not part of NYC polygons.


def test_borough_scope_and_out_of_scope_polygons_are_explicit(lookup, boundary_frame):
    totals = pd.DataFrame({"pickup_zone_id": [10], "pickup_count": [12]})
    mapped, _ = build_demand_map_data(boundary_frame, lookup, totals, [10])

    assert set(mapped.LocationID) == {10, 20}
    assert mapped.set_index("LocationID").loc[10, "in_filter_scope"]
    assert not mapped.set_index("LocationID").loc[20, "in_filter_scope"]
    assert mapped.set_index("LocationID").loc[20, "map_status"] == "Outside current filters"


def test_in_scope_zone_without_gold_row_is_not_confused_with_zero(lookup, boundary_frame):
    mapped, _ = build_demand_map_data(
        boundary_frame, lookup, pd.DataFrame(columns=["pickup_zone_id", "pickup_count"]), [10, 20],
    )
    row = mapped.set_index("LocationID").loc[10]

    assert pd.isna(row.pickup_count)
    assert row.map_status == "No Gold records"


def test_choropleth_and_selection_use_actual_location_ids(lookup, boundary_frame):
    totals = pd.DataFrame({"pickup_zone_id": [10], "pickup_count": [30]})
    mapped, _ = build_demand_map_data(boundary_frame, lookup, totals, [10, 20])
    figure = make_demand_choropleth(
        mapped, value_label="Forecast pickups", observed_label="Forecast demand",
        highlight_zone_ids=[10], selected_zone_id=10, hover_context="Period 2022-01-03",
    )

    assert figure.layout.title.text == "NYC taxi-zone pickups"
    assert sum(trace.type == "choropleth" for trace in figure.data) == 4
    assert "properties.LocationID" in {trace.featureidkey for trace in figure.data}
    assert figure.data[1].colorbar.title.text == "Forecast pickups"
    assert "Period 2022-01-03" in figure.data[0].hovertemplate
    assert "Period 2022-01-03" in figure.data[1].hovertemplate
    assert list(figure.data[2].locations) == [10]
    assert list(figure.data[3].locations) == [10]
    assert selected_zone_from_map_event({"selection": {"points": [{"location": 10}]}}) == 10
    assert selected_zone_from_map_event({"selection": {"points": [{"location": "bad"}]}}) is None


def test_map_selection_routes_in_scope_zone_to_existing_profile_and_flags_out_of_scope():
    state = {}

    assert apply_map_zone_selection(10, [10, 20], state) is True
    assert state["demand_map_profile_pending"] == 10
    assert apply_map_zone_selection(99, [10, 20], state) is False
    assert state["demand_map_out_of_scope_zone"] == 99
    assert apply_map_zone_selection(None, [10, 20], state) is False
    assert "demand_map_out_of_scope_zone" not in state
