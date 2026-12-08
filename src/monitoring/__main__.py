"""Unified CLI for the reusable batch monitoring operations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.monitoring.monitoring import monitor_feature_dataset, monitor_forecast_predictions
from src.monitoring.drift import detect_data_drift, detect_prediction_drift
from src.monitoring.quarantine import guard_data_file


def _period(value: str) -> tuple[int, int]:
    try:
        year_text, month_text = value.split("-", maxsplit=1)
        year, month = int(year_text), int(month_text)
        if not 1 <= month <= 12:
            raise ValueError
        return year, month
    except ValueError as exc:
        raise argparse.ArgumentTypeError("period must use YYYY-MM format") from exc


def _parquet(path: str) -> pd.DataFrame:
    return pd.read_parquet(Path(path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.monitoring")
    subparsers = parser.add_subparsers(dest="command", required=True)

    quality = subparsers.add_parser("data-quality", help="scan monthly feature partitions")
    quality.add_argument("--feature-dir", type=Path, default=None)
    quality.add_argument("--report-dir", type=Path, default=None)
    quality.add_argument("--expected-period", type=_period, action="append", default=None,
                         help="expected month in YYYY-MM format; repeat to detect missing partitions")

    data_drift = subparsers.add_parser("data-drift", help="compare two feature Parquet batches")
    data_drift.add_argument("--reference", required=True)
    data_drift.add_argument("--comparison", required=True)
    data_drift.add_argument("--report-dir", type=Path, default=None)

    prediction_log = subparsers.add_parser("log-predictions", help="validate and store one forecast batch")
    prediction_log.add_argument("--input", required=True, help="Parquet from forecast service output")
    prediction_log.add_argument("--output-dir", type=Path, default=None)

    prediction_drift = subparsers.add_parser("prediction-drift", help="compare two logged prediction batches")
    prediction_drift.add_argument("--reference", required=True)
    prediction_drift.add_argument("--comparison", required=True)
    prediction_drift.add_argument("--report-dir", type=Path, default=None)

    data_guard = subparsers.add_parser("data-guard", help="validate and quarantine a Parquet/CSV file")
    data_guard.add_argument("--input", required=True)
    data_guard.add_argument("--layer", choices=("auto", "bronze_trip", "feature_partition"), default="auto")
    data_guard.add_argument("--quarantine-dir", type=Path, default=None)
    data_guard.add_argument("--expected-period", type=_period, default=None)

    args = parser.parse_args(argv)
    if args.command == "data-quality":
        kwargs = {"report_dir": args.report_dir}
        if args.feature_dir is not None:
            kwargs["feature_dir"] = args.feature_dir
        if args.expected_period is not None:
            kwargs["expected_periods"] = args.expected_period
        result = monitor_feature_dataset(**kwargs)
    elif args.command == "data-drift":
        result = detect_data_drift(_parquet(args.reference), _parquet(args.comparison),
                                   report_dir=args.report_dir)
    elif args.command == "log-predictions":
        result = monitor_forecast_predictions(_parquet(args.input), output_dir=args.output_dir)
    elif args.command == "data-guard":
        _, result = guard_data_file(
            Path(args.input),
            dataset_layer=args.layer,
            quarantine_dir=args.quarantine_dir,
            expected_period=args.expected_period,
        )
    else:
        result = detect_prediction_drift(_parquet(args.reference), _parquet(args.comparison),
                                         report_dir=args.report_dir)
    print(json.dumps(result, indent=2, default=str))
    status = result.get("validation_status", result.get("status", result.get("drift_status")))
    return 0 if status not in {"FAIL", "INSUFFICIENT_DATA", "QUARANTINED_FILE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
