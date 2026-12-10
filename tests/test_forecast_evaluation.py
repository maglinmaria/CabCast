"""Tests for Forecast Studio Actual vs Predicted evaluation, metrics, leakage prevention, and backtesting."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from src.dashboard.forecast_evaluation import (
    MAX_BACKTEST_ORIGINS,
    align_forecast_with_actuals,
    compute_evaluation_metrics,
    evaluate_forecast_against_gold,
    retrieve_target_actuals,
    run_historical_backtest,
    select_backtest_origin_dates,
)
from src.dashboard.forecast_studio import (
    build_actual_vs_predicted_figure,
    format_comparison_table,
)
from src.models.forecast_service import forecast_next_24_hours
from src.models.model_loader import RegisteredDemandModel
from src.models.train import FEATURE_COLUMNS


FEATURE_PERIODS = tuple((year, month) for year in range(2019, 2023) for month in range(1, 13))


def _make_forecast_df(
    origin: str = "2022-12-30T23:00:00",
    zone_ids: tuple[int, ...] = (132, 161),
    *,
    include_uncertainty: bool = False,
) -> pd.DataFrame:
    origin_ts = pd.Timestamp(origin)
    rows = []
    for step in range(1, 25):
        ts = origin_ts + pd.Timedelta(step, unit="h")
        for zone in zone_ids:
            pred = float(10 + step if zone == 132 else 20 + step)
            row = {
                "forecast_timestamp": ts,
                "pickup_zone_id": int(zone),
                "predicted_pickup_count": pred,
                "model_name": "CabCast_Demand_Forecaster",
                "model_version": "1",
            }
            if include_uncertainty:
                row["predicted_lower"] = max(0.0, pred - 4.0)
                row["predicted_upper"] = pred + 5.0
                row["confidence_level"] = 0.80
            rows.append(row)
    return pd.DataFrame(rows)


def _write_gold_day(gold_dir: Path, target_day: date, zones: tuple[int, ...], counts_fn) -> Path:
    rows = []
    for hour in range(24):
        ts = pd.Timestamp(target_day) + pd.Timedelta(hour, unit="h")
        for zone in zones:
            val = counts_fn(hour, zone)
            if val is not None:
                rows.append({
                    "pickup_hour": ts,
                    "pickup_zone_id": np.int16(zone),
                    "pickup_count": np.int64(val),
                })
    frame = pd.DataFrame(rows, columns=["pickup_hour", "pickup_zone_id", "pickup_count"])
    path = gold_dir / f"year={target_day.year}" / f"month={target_day.month:02d}" / "part-00000.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = pd.read_parquet(path)
        frame = pd.concat([existing, frame], ignore_index=True).drop_duplicates(["pickup_hour", "pickup_zone_id"])
    frame.to_parquet(path, index=False)
    return path


def _write_feature_window(feature_dir: Path, start_ts: pd.Timestamp, end_ts: pd.Timestamp, zones=(1, 2)):
    rows = []
    for ts in pd.date_range(start_ts, end_ts, freq="h"):
        for zone in zones:
            rows.append({
                "pickup_hour": ts,
                "pickup_zone_id": np.int16(zone),
                "pickup_count": np.int64(5 + (ts.hour % 7) + zone),
                "day_of_week": np.int8(ts.dayofweek),
                "month": np.int8(ts.month),
                "is_weekend": ts.dayofweek in (5, 6),
                "is_holiday": False,
                "lag_1h": 6.0,
                "lag_24h": 7.0,
                "lag_168h": 8.0,
                "rolling_24h_mean": 6.5,
                "rolling_168h_mean": 7.2,
            })
    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    for (year, month), part in frame.groupby([frame["pickup_hour"].dt.year, frame["pickup_hour"].dt.month]):
        path = feature_dir / f"year={year}" / f"month={month:02d}" / "part-00000.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        part.to_parquet(path, index=False)


class _DeterministicBooster:
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return (
            features["origin_pickup_count"].to_numpy(dtype=float)
            + 0.5 * features["target_lag_168h"].to_numpy(dtype=float)
            + 0.1 * features["horizon"].to_numpy(dtype=float)
        )


def _fake_model(zones=frozenset({1, 2})) -> RegisteredDemandModel:
    return RegisteredDemandModel(
        booster=_DeterministicBooster(),
        name="CabCast_Demand_Forecaster",
        version="1",
        run_id="test-run",
        uri="models:/CabCast_Demand_Forecaster/1",
        metadata={"source_run_id": "test"},
        valid_zone_ids=zones,
    )


def test_retrieve_target_actuals_reads_real_gold_parquet_for_24h_window(tmp_path):
    _write_gold_day(tmp_path, date(2022, 12, 31), (132, 161), lambda hour, zone: hour * 2 + zone)
    # Write a distracting day that must not leak into the 24-hour target period.
    _write_gold_day(tmp_path, date(2022, 12, 30), (132, 161), lambda hour, zone: 9999)

    result = retrieve_target_actuals(
        "2022-12-30T23:00:00",
        [132],
        available_periods=((2022, 12),),
        gold_dir=tmp_path,
    )

    assert result["available"] is True
    assert result["status"] == "ok"
    assert result["target_date"] == date(2022, 12, 31)
    frame = result["frame"]
    assert len(frame) == 24
    assert set(frame["pickup_zone_id"]) == {132}
    assert frame["pickup_hour"].min() == pd.Timestamp("2022-12-31T00:00:00")
    assert frame["pickup_hour"].max() == pd.Timestamp("2022-12-31T23:00:00")
    assert frame.loc[frame["pickup_hour"].eq(pd.Timestamp("2022-12-31T05:00:00")), "pickup_count"].iloc[0] == 142


def test_retrieve_target_actuals_handles_unavailable_partition_gracefully(tmp_path):
    result = retrieve_target_actuals(
        "2022-12-31T23:00:00",
        [132],
        available_periods=((2022, 12),),
        gold_dir=tmp_path,
    )

    assert result["available"] is False
    assert result["status"] == "unavailable"
    assert "2023-01" in result["message"]
    assert result["frame"].empty


def test_retrieve_target_actuals_withholds_duplicate_or_corrupted_gold_rows():
    dup_df = pd.DataFrame([
        {"pickup_hour": pd.Timestamp("2022-12-31T00:00:00"), "pickup_zone_id": 132, "pickup_count": 10},
        {"pickup_hour": pd.Timestamp("2022-12-31T00:00:00"), "pickup_zone_id": 132, "pickup_count": 12},
    ])
    res = retrieve_target_actuals(
        "2022-12-30T23:00:00",
        [132],
        available_periods=((2022, 12),),
        gold_query=lambda *args: dup_df,
    )
    assert res["available"] is False
    assert res["status"] == "invalid"
    assert "duplicate" in res["message"]


def test_timestamp_and_zone_matching_aligns_exact_keys_out_of_order():
    forecast_df = _make_forecast_df("2022-12-30T23:00:00", (132, 161))
    # Build reversed/shuffled Gold actuals across both zones
    actual_rows = []
    for hour in reversed(range(24)):
        ts = pd.Timestamp("2022-12-31") + pd.Timedelta(hour, unit="h")
        actual_rows.append({"pickup_hour": ts, "pickup_zone_id": 161, "pickup_count": 100 + hour})
        actual_rows.append({"pickup_hour": ts, "pickup_zone_id": 132, "pickup_count": 50 + hour})
    actuals_df = pd.DataFrame(actual_rows)

    aligned = align_forecast_with_actuals(forecast_df, actuals_df, zone_id=132)
    frame = aligned["frame"]

    assert len(frame) == 24
    assert frame["pickup_zone_id"].unique().tolist() == [132]
    # step 1 (00:00) -> predicted 11.0, actual 50.0 -> error -39.0
    assert frame.iloc[0]["forecast_timestamp"] == pd.Timestamp("2022-12-31T00:00:00")
    assert frame.iloc[0]["predicted_pickup_count"] == pytest.approx(11.0)
    assert frame.iloc[0]["actual_pickup_count"] == pytest.approx(50.0)
    assert frame.iloc[0]["prediction_error"] == pytest.approx(-39.0)


def test_metric_calculations_exact_and_safe_zero_actual_demand():
    metrics = compute_evaluation_metrics([10.0, 20.0, 30.0], [12.0, 17.0, 33.0])
    # errors: +2, -3, +3 -> abs: 2+3+3=8, sq: 4+9+9=22, actual_sum: 60
    assert metrics["matched_count"] == 3
    assert metrics["mae"] == pytest.approx(8.0 / 3.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(22.0 / 3.0))
    assert metrics["wape_percent"] == pytest.approx(100.0 * 8.0 / 60.0)

    zero_actuals = compute_evaluation_metrics([0.0, 0.0, 0.0], [1.0, 2.0, 3.0])
    assert zero_actuals["matched_count"] == 3
    assert zero_actuals["mae"] == pytest.approx(2.0)
    assert zero_actuals["rmse"] == pytest.approx(np.sqrt(14.0 / 3.0))
    assert zero_actuals["wape_percent"] is None
    assert "zero" in zero_actuals["wape_note"].lower()


def test_missing_and_incomplete_actual_records_never_substitute_zero(tmp_path):
    # Only 20 of 24 hours written (hours 10..13 missing)
    _write_gold_day(
        tmp_path,
        date(2022, 12, 31),
        (132,),
        lambda hour, zone: None if hour in {10, 11, 12, 13} else 15,
    )
    forecast_df = _make_forecast_df("2022-12-30T23:00:00", (132,), include_uncertainty=True)

    evaluation = evaluate_forecast_against_gold(
        forecast_df,
        origin_timestamp="2022-12-30T23:00:00",
        zone_id=132,
        available_periods=((2022, 12),),
        gold_dir=tmp_path,
    )

    assert evaluation["actuals_status"] == "incomplete"
    assert "never substituted with zero" in evaluation["status_message"]
    assert evaluation["metrics"]["matched_count"] == 20
    assert evaluation["metrics"]["missing_count"] == 4

    frame = evaluation["frame"]
    missing_rows = frame.loc[frame["is_actual_missing"]]
    assert len(missing_rows) == 4
    assert missing_rows["actual_pickup_count"].isna().all()
    assert missing_rows["prediction_error"].isna().all()

    # Verify table & chart preserve uncertainty intervals and missing gaps
    table = format_comparison_table(frame)
    assert "Lower bound (P10)" in table.columns
    assert "Upper bound (P90)" in table.columns
    assert (table["Observation status"] == "Missing actual").sum() == 4
    assert table.loc[table["Observation status"] == "Missing actual", "Actual pickups"].isna().all()

    fig = build_actual_vs_predicted_figure(frame, zone_label="JFK Airport · Queens · 132")
    trace_names = [trace.name for trace in fig.data]
    assert "Predicted pickups" in trace_names
    assert "Actual pickups (Gold)" in trace_names
    assert any("CQR prediction interval" in (name or "") for name in trace_names)
    actual_trace = next(trace for trace in fig.data if trace.name == "Actual pickups (Gold)")
    assert actual_trace.connectgaps is False


def test_unavailable_gold_records_leave_actuals_na_instead_of_zero(tmp_path):
    forecast_df = _make_forecast_df("2022-12-31T23:00:00", (132,), include_uncertainty=True)
    evaluation = evaluate_forecast_against_gold(
        forecast_df,
        origin_timestamp="2022-12-31T23:00:00",
        zone_id=132,
        available_periods=((2022, 12),),
        gold_dir=tmp_path,
    )

    assert evaluation["actuals_status"] == "unavailable"
    assert evaluation["metrics"]["matched_count"] == 0
    assert evaluation["metrics"]["mae"] is None
    assert evaluation["metrics"]["rmse"] is None
    assert evaluation["metrics"]["wape_percent"] is None
    assert evaluation["frame"]["actual_pickup_count"].isna().all()
    assert evaluation["frame"]["prediction_error"].isna().all()


def test_target_day_actuals_are_never_used_as_prediction_inputs(tmp_path):
    feature_dir = tmp_path / "features"
    gold_dir = tmp_path / "gold"
    origin = pd.Timestamp("2022-01-08T23:00:00")
    model = _fake_model(zones=frozenset({1, 2}))

    # Baseline history only through 2022-01-08 23:00, plus normal target day 2022-01-09
    _write_feature_window(
        feature_dir,
        pd.Timestamp("2022-01-01T00:00:00"),
        pd.Timestamp("2022-01-09T23:00:00"),
        zones=(1, 2),
    )
    _write_gold_day(gold_dir, date(2022, 1, 9), (1, 2), lambda hour, zone: 20 + hour)

    pred_baseline = forecast_next_24_hours(origin, [1, 2], feature_dir=feature_dir, model=model)

    # Corrupt target-day (2022-01-09) demand in BOTH Gold and features with extreme values
    _write_gold_day(gold_dir, date(2022, 1, 9), (1, 2), lambda hour, zone: 999999)
    feat_path = feature_dir / "year=2022" / "month=01" / "part-00000.parquet"
    feat_df = pd.read_parquet(feat_path)
    target_mask = feat_df["pickup_hour"] > origin
    feat_df.loc[target_mask, ["pickup_count", "lag_1h", "lag_24h", "rolling_24h_mean", "rolling_168h_mean"]] = 999999
    feat_df.to_parquet(feat_path, index=False)

    pred_after_target_mutation = forecast_next_24_hours(origin, [1, 2], feature_dir=feature_dir, model=model)
    pd.testing.assert_frame_equal(pred_baseline, pred_after_target_mutation)

    # Even deleting target-day rows completely from features yields the exact same predictions
    feat_df.loc[~target_mask].to_parquet(feat_path, index=False)
    pred_without_target_rows = forecast_next_24_hours(origin, [1, 2], feature_dir=feature_dir, model=model)
    pd.testing.assert_frame_equal(pred_baseline, pred_without_target_rows)


def test_historical_backtesting_selects_dates_and_aggregates_independently(tmp_path):
    feature_dir = tmp_path / "features"
    gold_dir = tmp_path / "gold"
    model = _fake_model(zones=frozenset({1, 2}))

    _write_feature_window(
        feature_dir,
        pd.Timestamp("2022-01-01T00:00:00"),
        pd.Timestamp("2022-01-12T23:00:00"),
        zones=(1, 2),
    )
    # Write Gold actuals for 2022-01-09 and 2022-01-10, intentionally omit 2022-01-11
    _write_gold_day(gold_dir, date(2022, 1, 9), (1, 2), lambda hour, zone: 10 + hour)
    _write_gold_day(gold_dir, date(2022, 1, 10), (1, 2), lambda hour, zone: 12 + hour)

    dates, error = select_backtest_origin_dates(
        date(2022, 1, 8),
        date(2022, 1, 10),
        step_days=1,
        available_periods=((2022, 1),),
    )
    assert error is None
    assert dates == [date(2022, 1, 8), date(2022, 1, 9), date(2022, 1, 10)]

    too_many, cap_err = select_backtest_origin_dates(
        date(2022, 1, 8),
        date(2022, 1, 30),
        step_days=1,
        available_periods=((2022, 1),),
    )
    assert too_many == []
    assert f"at most {MAX_BACKTEST_ORIGINS}" in cap_err

    seen_origins = []

    def local_forecast_caller(base_url, request, *, post=httpx.post):
        seen_origins.append(request["origin_timestamp"])
        return forecast_next_24_hours(
            request["origin_timestamp"],
            request["zone_ids"],
            feature_dir=feature_dir,
            model=model,
        )

    backtest = run_historical_backtest(
        dates,
        [1, 2],
        base_url="http://127.0.0.1:8000",
        valid_zone_ids=[1, 2],
        available_periods=((2022, 1),),
        gold_periods=((2022, 1),),
        gold_dir=gold_dir,
        forecast_caller=local_forecast_caller,
    )

    assert seen_origins == ["2022-01-08T23:00:00", "2022-01-09T23:00:00", "2022-01-10T23:00:00"]
    agg = backtest["aggregate_metrics"]
    assert agg["origins_requested"] == 3
    assert agg["origins_with_complete_actuals"] == 2
    assert agg["matched_observations"] == 96  # 2 dates * 2 zones * 24 hours
    assert agg["expected_observations"] == 144  # 3 dates * 2 zones * 24 hours
    assert agg["missing_observations"] == 48
    assert agg["mae"] is not None and agg["rmse"] is not None and agg["wape_percent"] is not None
    assert len(backtest["warnings"]) == 1
    assert "2022-01-11" in backtest["warnings"][0]

    # Check pooled aggregate matches matched_rows directly
    matched = backtest["matched_rows"].dropna(subset=["actual_pickup_count"])
    expected_metrics = compute_evaluation_metrics(matched["actual_pickup_count"], matched["predicted_pickup_count"])
    assert agg["mae"] == pytest.approx(expected_metrics["mae"])
    assert agg["rmse"] == pytest.approx(expected_metrics["rmse"])
    assert agg["wape_percent"] == pytest.approx(expected_metrics["wape_percent"])


class _FakeStreamlitColumn:
    def __init__(self, parent):
        self._parent = parent

    def metric(self, label, value, *args, **kwargs):
        self._parent.metrics.append((label, value))

    def date_input(self, label, value=None, **kwargs):
        return value

    def selectbox(self, label, options=(), **kwargs):
        return options[0] if options else None

    def toggle(self, label, value=False, **kwargs):
        return value


class _FakeStreamlitContext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeStreamlit:
    def __init__(self, session_state):
        self.session_state = session_state
        self.markdowns: list[str] = []
        self.metrics: list[tuple[str, str]] = []
        self.charts: list[object] = []
        self.dataframes: list[pd.DataFrame] = []
        self.warnings: list[str] = []
        self.infos: list[str] = []

    def markdown(self, text, **kwargs):
        self.markdowns.append(str(text))

    def caption(self, text, **kwargs):
        self.markdowns.append(str(text))

    def info(self, text, **kwargs):
        self.infos.append(str(text))

    def warning(self, text, **kwargs):
        self.warnings.append(str(text))

    def error(self, text, **kwargs):
        self.warnings.append(str(text))

    def columns(self, spec, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [_FakeStreamlitColumn(self) for _ in range(count)]

    def expander(self, *args, **kwargs):
        return _FakeStreamlitContext()

    def spinner(self, *args, **kwargs):
        return _FakeStreamlitContext()

    def multiselect(self, label, options=(), default=None, **kwargs):
        return list(default) if default is not None else list(options)

    def date_input(self, label, value=None, **kwargs):
        return value

    def selectbox(self, label, options=(), **kwargs):
        return options[0] if options else None

    def toggle(self, label, value=False, **kwargs):
        return value

    def button(self, *args, **kwargs):
        return False

    def download_button(self, *args, **kwargs):
        return False

    def link_button(self, *args, **kwargs):
        return False

    def metric(self, label, value, *args, **kwargs):
        self.metrics.append((label, value))

    def dataframe(self, df, **kwargs):
        self.dataframes.append(df)

    def plotly_chart(self, fig, **kwargs):
        self.charts.append(fig)


def test_render_forecast_studio_includes_evaluation_section_and_preserves_original_sections(tmp_path):
    from src.dashboard.forecast_studio import render_forecast_studio

    feature_dir = tmp_path / "features"
    gold_dir = tmp_path / "gold"
    _write_feature_window(
        feature_dir,
        pd.Timestamp("2022-12-20T00:00:00"),
        pd.Timestamp("2022-12-31T23:00:00"),
        zones=(132,),
    )
    _write_gold_day(gold_dir, date(2022, 12, 31), (132,), lambda hour, zone: 20 + hour)

    forecast_df = _make_forecast_df("2022-12-30T23:00:00", (132,), include_uncertainty=True)
    fake_st = _FakeStreamlit(session_state={
        "forecast_result": forecast_df,
        "forecast_request": {
            "origin_timestamp": "2022-12-30T23:00:00",
            "zone_ids": [132],
            "include_uncertainty": True,
        },
        "forecast_uncertainty": {"evaluated_coverage": 0.802},
        "forecast_generated_at": "2026-12-10T12:00:00+00:00",
    })

    render_forecast_studio(
        fake_st,
        api_url="http://127.0.0.1:8000",
        api_health={"reachable": True, "url": "http://127.0.0.1:8000", "service": "CabCast Forecast API"},
        zone_records=[{"LocationID": 132, "Borough": "Queens", "Zone": "JFK Airport"}],
        feature_dir=feature_dir,
        gold_dir=gold_dir,
        gold_availability={"available": True, "periods": ((2022, 12),)},
    )

    joined_text = "\n".join(fake_st.markdowns)
    assert "Forecast Studio" in joined_text
    assert "Forecast results" in joined_text
    assert "24-hour demand profile" in joined_text
    assert "Forecast Evaluation — Actual vs Predicted" in joined_text
    assert "Evaluation of this selected historical forecast only" in joined_text
    assert "80% prediction accuracy" not in joined_text

    metric_labels = [label for label, _ in fake_st.metrics]
    assert "MAE (Mean Absolute Error)" in metric_labels
    assert "RMSE (Root Mean Squared Error)" in metric_labels
    assert "WAPE (Weighted Absolute % Error)" in metric_labels

    # Both the original 24h demand chart and the Actual vs Predicted chart are rendered
    assert len(fake_st.charts) == 2
    eval_chart_traces = [trace.name for trace in fake_st.charts[1].data]
    assert "Predicted pickups" in eval_chart_traces
    assert "Actual pickups (Gold)" in eval_chart_traces

    # Comparison table includes timestamp, actual, predicted, error, and preserved CQR bounds
    comparison_table = fake_st.dataframes[-1]
    assert {
        "Timestamp",
        "Actual pickups",
        "Predicted pickups",
        "Prediction error (Predicted - Actual)",
        "Lower bound (P10)",
        "Upper bound (P90)",
    }.issubset(comparison_table.columns)


def test_real_2022_gold_retrieval_and_forecast_evaluation(monkeypatch):
    project_root = Path(__file__).resolve().parents[1]
    gold_file = project_root / "data" / "gold" / "year=2022" / "month=12" / "part-00000.parquet"
    feature_file = project_root / "data" / "features" / "year=2022" / "month=12" / "part-00000.parquet"
    registry_db = project_root / "output" / "mlflow.db"
    if not all(path.is_file() for path in (gold_file, feature_file, registry_db)):
        pytest.skip("Local Gold, feature, or MLflow registry artifacts are not available")
    pytest.importorskip("mlflow")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    forecast_df = forecast_next_24_hours(
        "2022-12-30T23:00:00",
        [132],
        include_uncertainty=True,
    )
    evaluation = evaluate_forecast_against_gold(
        forecast_df,
        origin_timestamp="2022-12-30T23:00:00",
        zone_id=132,
        gold_dir=project_root / "data" / "gold",
    )

    assert evaluation["actuals_status"] == "complete"
    assert evaluation["metrics"]["matched_count"] == 24
    assert evaluation["metrics"]["missing_count"] == 0
    assert np.isfinite(evaluation["metrics"]["mae"])
    assert np.isfinite(evaluation["metrics"]["rmse"])
    assert evaluation["metrics"]["wape_percent"] is not None
    assert evaluation["has_uncertainty"] is True
    assert evaluation["interval_coverage"] is not None
