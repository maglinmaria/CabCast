# CabCast Dashboard

The Streamlit dashboard is a read-only analytics and forecast client. It reads
local Gold and Feature Parquet data, the TLC zone lookup, MLflow Registry
metadata, and the archived evaluation report. Mobility Intelligence aggregates
historical Gold records. Forecast Studio submits explicit requests to FastAPI;
the dashboard does not load the model or duplicate forecast logic. No section
shows current taxi activity.

Install project requirements and launch from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run src/dashboard/app.py
```

The dashboard is available at <http://localhost:8501>. Start the API separately
with the command in [api.md](api.md) to show its live process-health state. The
dashboard checks `http://127.0.0.1:8000` by default; set `CABCAST_API_URL` to use
another local API URL. `CABCAST_BASE_DIR` can point to a different project data
and output root.

The four workspaces are Command Center, Mobility Intelligence, Forecast Studio,
and MLOps Observatory. Command Center summarizes historical pickup totals,
coverage, zones, API reachability, model registration, evaluation, data quality,
and the latest governance decision. Mobility Intelligence opens on the NYC
taxi-zone map and includes filtered rankings and trends, forecast hotspot
recommendations, and historical demand-shift replay. Forecast Studio sends
explicit requests to the existing API. MLOps Observatory combines Registry
performance, Champion-Challenger governance, uncertainty calibration, Data
Quality Guard, and historical drift analysis. The independent Fleet Intelligence,
Hotspot Recommendations, Demand Intelligence, and COVID replay pages have been
consolidated; their underlying analysis modules and artifacts remain available.

The feature data currently ends in December 2022. Taxi zone reference rows are
static geography, not vehicle positions. API health confirms only that the API
process responds; it does not establish model or historical-data readiness.

## Mobility Intelligence

Demand Intelligence reads hourly aggregates from `data/gold/year=YYYY/month=MM/part-00000.parquet`.
The Gold schema is `pickup_hour` (naive hourly timestamp), `pickup_zone_id`
(TLC LocationID), and `pickup_count` (hourly pickups). The repository contains
48 monthly Gold partitions spanning January 2019 through December 2022. The
TLC lookup at `data/bronze/reference/taxi_zone_lookup.csv` supplies `LocationID`,
`Borough`, and `Zone`; zone joins use `pickup_zone_id == LocationID`.

The page filters a historical-period preset or custom date range, weekdays, hour range, boroughs, an optional subset of zones
for comparison, and a selected zone profile. The date range is bounded by
available Gold partitions. The charts show
hourly pickup totals, average daily pickups by weekday, average weekday-hour
intensity, weekday/weekend comparison, daily or monthly trends, top 10 zones, and selected-zone hourly and historical trends. Weekly and heatmap values are normalized by
observed date so weekdays with more dates in the selected interval do not gain
an artificial advantage. The page states the selected period and filters.

Reads use PyArrow Dataset with Hive `year`/`month` partition pruning, an exact
date predicate, a selected-zone predicate, and only the three Gold columns.
The scan processes bounded Arrow batches and retains only chart-grain daily,
hourly, weekday-hour, zone, and zone-hour summaries. This supports the full
available historical date range without materializing all hourly-zone rows in
memory. The app caches compact aggregates for one hour, with up to 12 entries;
the cache key includes dates, weekdays, hours, zone IDs, and Gold directory. Changing the
profile zone reuses those aggregates without rescanning Parquet. No raw Silver
files are read, no derived cache files are created, and source partitions are
not modified.

### Geographic demand map

The map uses the official NYC TLC Taxi Zone Shapefile archive at
[`taxi_zones.zip`](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip),
listed on the [TLC Trip Record Data page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
The downloaded archive is preserved at
`data/bronze/reference/taxi_zones.zip`; source URL, download date, archive
SHA-256, format, and CRS details are recorded in
`data/bronze/reference/taxi_zones_source.md`. It contains 263 polygon or
multipolygon features in EPSG:2263 (NAD83 / New York Long Island, US survey
feet). The dashboard validates geometry and joins `LocationID` to the existing
`taxi_zone_lookup.csv` `LocationID`, then reprojects the polygons to EPSG:4326
for Plotly. The lookup file is not overwritten.

Demand colors come from the same bounded, cached Gold aggregation used by the
other Demand Intelligence charts; the map does not load the full Gold dataset.
Date, hour range, borough, and selected-zone filters therefore apply to map
values as well. Hover shows zone, borough, ID, and pickups. Clicking a zone
inside the active borough/zone scope selects that zone in the existing profile
control and updates its hourly profile. A clicked zone outside that scope is
identified and requires the user to adjust filters. Observed zero pickups use
the low end of the demand scale; zones with no Gold row and polygons outside
the active filters are shown in neutral gray.

The map limits polygons to the five NYC boroughs. EWR is excluded even though
the archive includes its polygon. Lookup IDs 264 (Unknown) and 265 (Outside of
NYC) have no official polygons; when selected by the existing filters, their
Gold demand remains visible in a separate non-spatial table. Missing or invalid
geometries and unmatched boundary/lookup IDs are reported in the page rather
than represented with approximate shapes. Static normalized geometries are
cached for one day; only compact filtered demand aggregates are joined during
interaction. GeoPandas is the added dependency for Shapefile reading, CRS
conversion, and geometry validation.

To use the page, launch the dashboard as above, choose **Mobility Intelligence**
in the sidebar, open **Taxi demand map**, then adjust its period/date, weekday, hour, borough, zone comparison, and profile
controls. Only dates covered by complete Gold monthly partitions are accepted.
All results are historical NYC Yellow Taxi aggregates; the latest available
date is December 31, 2022.

## Mobility Intelligence ? Historical Demand Drift Replay

This section is a historical replay over Gold and Feature partitions; it is not
live monitoring or current taxi demand. Select one or more phases and boroughs:
Pre-pandemic (2019), Pandemic (2020), and Recovery (2021–2022). Choose a
reference phase to calculate absolute and percentage changes. The source
partitions remain read-only.

Demand summaries reuse the dashboard's bounded Gold aggregation query. Overall,
borough, zone, hourly, and weekday results are calculated from actual
pickup_count values. Unequal period lengths are normalized by observed Gold
dates. Zone and borough change tables leave missing values blank rather than
interpreting missing records as zero. The map reuses the official TLC polygon
choropleth and colors zones by average daily Gold pickups for the selected map
phase. It supports a selected-zone hourly profile across the chosen phases.

Feature drift compares the actual engineered Feature data for the selected
borough zone set using the existing monitoring detect_data_drift function.
Feature samples use a deterministic sample of at most 2,000 rows per monthly
partition; sample counts and status are shown. This avoids loading multi-million
row annual feature sets into Streamlit. The monitor's existing PSI/TVD scores
and thresholds are shown: below 0.10 stable, 0.10 to under 0.20 warning, and
0.20 or higher drift. The replay does not write monitoring reports. If there is
no persisted report for the selected periods, the page says so while showing
the on-demand replay results from the existing monitoring function.

Gold pickup-demand changes and Feature input-distribution drift are different
observations. Neither establishes forecast errors or model-performance
degradation. The repository has actual 2021 validation and untouched 2022
final-test reports. Their LightGBM results are shown by split: 2021 validation
MAE 2.4841, RMSE 8.5142, WAPE 20.19%; 2022 final test MAE 3.2388, RMSE
11.4531, WAPE 20.18%. The evaluation splits have different roles and should
not be read as a controlled degradation study or evidence that demand drift
caused metric differences.

All periods end by December 2022. This page does not connect to live data, taxi
positions, or vehicle availability.

## Forecast Studio

Forecast Studio calls the existing FastAPI `POST /forecast` endpoint when the
user presses **Generate Forecast**. It never loads MLflow or runs model
inference in Streamlit. Set `CABCAST_API_URL` to the API base URL; the default
is `http://127.0.0.1:8000`. The dashboard checks that URL's `/health` endpoint
and displays API reachability, but a healthy response confirms process
availability only.

The page uses taxi-zone IDs, names, and boroughs from
`data/bronze/reference/taxi_zone_lookup.csv`. Search the zone selector by name
or ID, optionally filter by borough/group, and select one or more zones. The
request body matches the API schema:

```json
{
  "origin_timestamp": "2022-12-31T23:00:00",
  "zone_ids": [132, 161]
}
```

The origin is timezone-naive and fixed at 23:00. The date picker is bounded by
the available Feature partitions and excludes dates before seven preceding
days can exist; with the current data this yields 2019-01-08 through
2022-12-31. The UI checks that all monthly partitions covering the required
169-hour interval are present. The API then checks the complete all-zone
hourly feature grid. Missing or incomplete rows return a clear API error; the
dashboard does not shift the chosen date or fabricate features. Since Features
end in December 2022, forecast targets extend at most into January 2023 and
are historical demonstrations, not current forecasts.

Successful responses retain the API's actual prediction rows in Streamlit
session state. If a later request fails, the last successful result remains
visible and is labeled with its submitted origin and zones. Results include
model name/version, totals, average combined hourly demand, peak hour, selected
zone rankings and peaks, individual and combined Plotly series, a sortable
hourly table, and a CSV download. The CSV uses the returned timestamps, zone
IDs, and predictions, with zone names and boroughs added from the lookup.
Connection/timeouts, API 422 validation errors, 503 history/model errors,
unexpected HTTP failures, and malformed responses are shown without exposing
stack traces or local implementation paths.

The optional historical context compares the forecast target weekday with up
to eight prior occurrences of that same weekday in Gold, using the same
selected zones. It sums actual pickups across the selected zones for each
date/hour, then averages by hour across the comparison dates. At least four
prior dates and a complete selected zone-hour grid are required. If the period
does not meet those requirements, the comparison is withheld with an
explanation. Historical actuals are labeled separately from predictions and
are never presented as live demand.

Start the API with the command in [api.md](api.md), then launch the dashboard
using the command above. The Forecast Studio provides a link to Swagger UI
(`/docs`) when the API health endpoint is reachable.

## Mobility Intelligence ? Forecast Hotspots

Choose a historical feature-backed forecast origin date and one or more of the
five NYC boroughs, then select **Generate recommendations**. The origin remains
fixed at 23:00. The page sends the selected borough zones in one request to the
existing FastAPI POST /forecast endpoint and validates the complete 24-hour
response using the same client/parser as Forecast Studio. No request is sent on
ordinary page reruns. Hotspot results use separate session state, so they do not
replace Forecast Studio results; if a later request fails, the last successful
hotspot results remain visible with the failure message.

For the same zone set, the dashboard reuses Forecast Studio's historical Gold
comparison loader. It averages pickup counts by zone and clock hour across up
to eight previous occurrences of the forecast target's weekday, requiring at
least four dates and a complete zone-hour grid. Missing or incomplete history
is withheld and labeled unavailable. Historical totals are the sum of those
24 hourly means, comparable to each zone's 24-hour API forecast. A zero
historical total has a valid absolute change but no percentage change; the UI
states that the percentage is undefined.

Zones are ranked with a within-selection score: 40% forecast total, 15%
historical total, 15% absolute uplift, 15% percentage uplift when the baseline
is positive, and 15% forecast-hour smoothness (lower coefficient of variation
scores higher). When a component is unavailable, that component is omitted and
the remaining weights are renormalized. The High demand label marks forecast
totals at or above the selected set's 75th percentile; Increasing demand means
the forecast exceeds the comparable historical total. When the baseline is
zero, only absolute increase is reported and its percentage is left undefined.
Recommendations distinguish high forecast demand from increasing demand and
show the forecast peak hour, change, consistency, and the reason for each
ranking. The map reuses the official TLC
choropleth, colors zones by 24-hour forecast demand, outlines the top ten ranked
zones, and displays a selected zone's hourly forecast against its comparable
Gold hourly average.

The comparison describes historical patterns, not a guarantee of future
demand. Results are a historical demonstration only: both Gold and Feature data
end in December 2022. The dashboard does not provide live vehicle tracking,
driver availability, or a dispatch recommendation.

## Signature MLOps & Governance Integrations

- **MLOps Observatory — Data Quality Guard & Quarantine**: The MLOps Observatory includes the **Data Quality Guard & Quarantine** view displaying total guard runs, accepted vs rejected records, aggregated rejection-reason charts, quarantine history, and a record/file inspector with CSV export. Users can run non-destructive validation against stored Feature/Bronze partitions or uploaded CSV/Parquet batches.
- **Forecast Studio — Confidence-Aware Forecasting**: Forecast Studio includes calibrated 80% prediction intervals (`Lower P10`, `Expected`, `Upper P90`) via `include_uncertainty: true` on `POST /forecast`, rendering interactive uncertainty bands on the 24-hour Plotly chart, zone-level interval tables, CSV export columns, and clear statistical explanations.
- **MLOps Observatory — Champion–Challenger & Calibration**: The Observatory provides side-by-side 2021 validation comparisons (MAE, RMSE, WAPE, improve/regress status, by-horizon charts), interactive Challenger training/evaluation, explicit human approval/rejection controls with reviewer and rationale requirements, MLflow Registry & governance audit history, and 2021 Q4 Mondrian CQR calibration diagnostics.
