import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.models import train
from src.monitoring.retraining import (
    compare_validation_metrics,
    run_controlled_retraining,
)


class _FakeMLflow:
    def __init__(self):
        self.run_number = 0
        self.logged_metrics = []
        self.logged_artifacts = []

    def set_tracking_uri(self, uri):
        self.tracking_uri = uri

    def set_experiment(self, name):
        self.experiment_name = name

    def get_experiment_by_name(self, name):
        return SimpleNamespace(experiment_id="experiment-1")

    @contextmanager
    def start_run(self, **kwargs):
        self.run_number += 1
        run = SimpleNamespace(info=SimpleNamespace(run_id=f"comparison-{self.run_number}"))
        yield run

    def set_tags(self, tags):
        pass

    def log_params(self, params):
        pass

    def log_metrics(self, metrics):
        self.logged_metrics.append(metrics)

    def log_artifact(self, path, artifact_path=None):
        self.logged_artifacts.append((path, artifact_path))


class _PredictionModel:
    def __init__(self, value):
        self.value = value

    def predict(self, frame):
        return np.full(len(frame), self.value, dtype=float)


def _workflow_fakes(tmp_path, monkeypatch, incumbent_value=20.0):
    feature_dir_before = train.FEATURE_DIR
    candidate_path = tmp_path / "candidate.txt"
    candidate_path.write_text("candidate model artifact")

    def train_candidate(**kwargs):
        model_dir = Path(kwargs["model_dir"])
        model_dir.mkdir(parents=True, exist_ok=True)
        path = model_dir / "lightgbm_demand_model.txt"
        path.write_text("candidate model artifact")
        return {"run_id": "training-run-1", "model_path": str(path)}

    def build_validation(year, stride):
        assert year == 2021
        assert stride == 1
        frame = pd.DataFrame({column: [0, 1] for column in train.MODEL_FEATURES})
        frame["target"] = [10.0, 10.0]
        frame["target_lag_168h"] = [10.0, 10.0]
        frame["horizon"] = [1, 2]
        return frame

    incumbent = SimpleNamespace(booster=_PredictionModel(incumbent_value))
    candidate = _PredictionModel(10.0)
    register_calls = []

    def register(path, **kwargs):
        register_calls.append((path, kwargs))
        return {"model_name": "CabCast_Demand_Forecaster", "version": "2",
                "model_uri": "models:/CabCast_Demand_Forecaster/2",
                "production_promotion": "not_performed"}

    fake_mlflow = _FakeMLflow()
    return {
        "train_fn": train_candidate,
        "sample_builder": build_validation,
        "incumbent_loader": lambda: incumbent,
        "candidate_loader": lambda path: candidate,
        "register_fn": register,
        "mlflow_module": fake_mlflow,
        "register_calls": register_calls,
        "fake_mlflow": fake_mlflow,
        "feature_dir_before": feature_dir_before,
    }


def _run(tmp_path, monkeypatch, *, approved=False, incumbent_value=20.0):
    fakes = _workflow_fakes(tmp_path, monkeypatch, incumbent_value)
    report = run_controlled_retraining(
        approved=approved,
        tracking_uri="sqlite:///test.db",
        candidate_root=tmp_path / "candidates",
        report_dir=tmp_path / "reports",
        train_fn=fakes["train_fn"],
        sample_builder=fakes["sample_builder"],
        incumbent_loader=fakes["incumbent_loader"],
        candidate_loader=fakes["candidate_loader"],
        register_fn=fakes["register_fn"],
        mlflow_module=fakes["mlflow_module"],
    )
    return report, fakes


def test_metric_gate_requires_all_metrics_within_limit_and_improvement():
    incumbent = {"n": 100, "mae": 10.0, "rmse": 12.0, "wape_percent": 20.0}
    accepted = compare_validation_metrics(
        {"n": 100, "mae": 9.9, "rmse": 12.0, "wape_percent": 19.9}, incumbent
    )
    rejected = compare_validation_metrics(
        {"n": 100, "mae": 9.0, "rmse": 12.2, "wape_percent": 19.0}, incumbent
    )

    assert accepted["accepted"]
    assert not rejected["accepted"]
    assert any("rmse" in reason for reason in rejected["reasons"])


def test_candidate_workflow_trains_compares_and_logs_report(tmp_path, monkeypatch):
    report, fakes = _run(tmp_path, monkeypatch)

    assert report["decision"] == "ACCEPTED"
    assert report["validation_rows"] == 2
    assert report["final_holdout_accessed"] is False
    assert report["comparison_run_id"] == "comparison-1"
    assert report["candidate_metrics"]["mae"] < report["incumbent_metrics"]["mae"]
    assert fakes["fake_mlflow"].logged_metrics
    assert fakes["fake_mlflow"].logged_artifacts
    assert json.loads(Path(report["report_path"]).read_text())["decision"] == "ACCEPTED"
    assert train.FEATURE_DIR == fakes["feature_dir_before"]


def test_candidate_is_not_registered_without_explicit_approval(tmp_path, monkeypatch):
    report, fakes = _run(tmp_path, monkeypatch, approved=False)

    assert report["comparison"]["accepted"]
    assert report["registration"] is None
    assert fakes["register_calls"] == []
    assert any("approval" in reason for reason in report["decision_reasons"])


def test_rejected_candidate_is_not_registered_even_if_approved(tmp_path, monkeypatch):
    report, fakes = _run(tmp_path, monkeypatch, approved=True, incumbent_value=10.0)

    assert report["decision"] == "REJECTED"
    assert report["registration"] is None
    assert fakes["register_calls"] == []


def test_passing_candidate_registers_only_after_explicit_approval(tmp_path, monkeypatch):
    report, fakes = _run(tmp_path, monkeypatch, approved=True, incumbent_value=20.0)

    assert report["decision"] == "ACCEPTED"
    assert report["approval"] is True
    assert report["registration"]["version"] == "2"
    assert report["registration"]["production_promotion"] == "not_performed"
    assert len(fakes["register_calls"]) == 1
    _, kwargs = fakes["register_calls"][0]
    assert kwargs["comparison_run_id"] == report["comparison_run_id"]
