"""Tests for Champion-Challenger comparison, approval safeguards, and governance."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.models import champion_challenger as cc
from src.models import train
from src.models.model_loader import REGISTERED_MODEL_NAME, resolve_champion_version


class _FakeMLflow:
    def __init__(self):
        self.run_number = 0
        self.logged_metrics = []
        self.logged_tags = []

    def set_tracking_uri(self, uri):
        self.tracking_uri = uri

    def set_experiment(self, name):
        self.experiment_name = name

    def get_experiment_by_name(self, name):
        return SimpleNamespace(experiment_id="1")

    @contextmanager
    def start_run(self, **kwargs):
        self.run_number += 1
        yield SimpleNamespace(info=SimpleNamespace(run_id=f"cc-run-{self.run_number}"))

    def set_tags(self, tags):
        self.logged_tags.append(tags)

    def log_params(self, params):
        pass

    def log_metrics(self, metrics):
        self.logged_metrics.append(metrics)


class _ConstModel:
    def __init__(self, value: float):
        self.value = value

    def predict(self, frame):
        return np.full(len(frame), self.value, dtype=float)


def _validation_frame():
    frame = pd.DataFrame({col: [1, 2] for col in train.MODEL_FEATURES})
    frame["target"] = [10.0, 10.0]
    frame["target_lag_168h"] = [10.0, 10.0]
    frame["horizon"] = [1, 2]
    return frame


def test_metric_comparison_identifies_improvements_and_regressions():
    rows = cc.summarize_metric_comparison(
        {"mae": 2.3, "rmse": 9.0, "wape_percent": 19.0},
        {"mae": 2.5, "rmse": 8.5, "wape_percent": 19.0},
    )
    by_key = {row["metric_key"]: row for row in rows}
    assert by_key["mae"]["status"] == "IMPROVED"
    assert by_key["rmse"]["status"] == "REGRESSED"
    assert by_key["wape_percent"]["status"] == "UNCHANGED"


def test_evaluate_candidate_against_champion_never_promotes_and_logs_audit(tmp_path):
    candidate_path = tmp_path / "challenger.txt"
    candidate_path.write_text("dummy", encoding="utf-8")
    champion = SimpleNamespace(
        booster=_ConstModel(15.0),
        name=REGISTERED_MODEL_NAME,
        version="1",
        run_id="champ-run-1",
        uri=f"models:/{REGISTERED_MODEL_NAME}/1",
    )
    fake_mlflow = _FakeMLflow()

    report = cc.evaluate_candidate_against_champion(
        candidate_path,
        challenger_label="Challenger A",
        tracking_uri="sqlite:///test.db",
        report_dir=tmp_path / "retraining",
        governance_dir=tmp_path / "governance",
        sample_builder=lambda year, stride: _validation_frame(),
        champion_loader=lambda: champion,
        candidate_loader=lambda path: _ConstModel(10.0),
        mlflow_module=fake_mlflow,
    )

    assert report["decision"] == "ACCEPTED"
    assert report["promotion_status"] == "PENDING_APPROVAL"
    assert report["final_holdout_accessed"] is False
    assert report["approval"] is False
    assert report["candidate_metrics"]["mae"] == pytest.approx(0.0)
    assert report["incumbent_metrics"]["mae"] == pytest.approx(5.0)
    assert Path(report["report_path"]).is_file()

    history = cc.load_governance_history(tmp_path / "governance")
    assert len(history) == 1
    assert history[0]["action"] == "EVALUATED"
    assert history[0]["champion_version"] == "1"


def test_promotion_safeguards_require_explicit_approval_reviewer_and_passing_gate(tmp_path):
    report_path = tmp_path / "comparison.json"
    passing_report = {
        "final_holdout_accessed": False,
        "comparison": {"accepted": True, "reasons": ["Passed"]},
        "decision": "ACCEPTED",
        "challenger_version": "2",
        "incumbent_metrics": {"n": 2, "mae": 5.0, "rmse": 5.0, "wape_percent": 50.0},
        "candidate_metrics": {"n": 2, "mae": 0.0, "rmse": 0.0, "wape_percent": 0.0},
    }
    report_path.write_text(json.dumps(passing_report), encoding="utf-8")

    with pytest.raises(cc.ApprovalRequiredError, match="Explicit human approval"):
        cc.promote_challenger_to_champion(
            report_path=report_path, approved=False, reviewer="alice", rationale="looks good",
        )
    with pytest.raises(cc.ApprovalRequiredError, match="Reviewer"):
        cc.promote_challenger_to_champion(
            report_path=report_path, approved=True, reviewer="  ", rationale="looks good",
        )
    with pytest.raises(cc.ApprovalRequiredError, match="rationale"):
        cc.promote_challenger_to_champion(
            report_path=report_path, approved=True, reviewer="alice", rationale="",
        )

    failing_path = tmp_path / "failing.json"
    failing_report = {
        "final_holdout_accessed": False,
        "comparison": {"accepted": False, "reasons": ["RMSE regressed"]},
        "decision": "REJECTED",
        "challenger_version": "2",
    }
    failing_path.write_text(json.dumps(failing_report), encoding="utf-8")
    with pytest.raises(cc.ApprovalRequiredError, match="did not pass validation gate"):
        cc.promote_challenger_to_champion(
            report_path=failing_path, approved=True, reviewer="alice", rationale="override attempt",
        )


def test_promote_and_reject_update_mlflow_alias_and_preserve_prior_versions(tmp_path):
    import lightgbm as lgb
    import mlflow
    from mlflow import MlflowClient

    db_path = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(train.EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=tracking_uri)

    X = pd.DataFrame({col: [1.0, 2.0, 3.0, 4.0] for col in train.MODEL_FEATURES})
    y = np.array([1.0, 2.0, 3.0, 4.0])
    booster = lgb.train(
        {"objective": "poisson", "verbosity": -1},
        lgb.Dataset(X, label=y),
        num_boost_round=2,
    )
    cand_path = tmp_path / "cand.txt"
    booster.save_model(str(cand_path))

    with mlflow.start_run(run_name="v1"):
        mlflow.lightgbm.log_model(
            lgb_model=booster, name="model", registered_model_name=REGISTERED_MODEL_NAME,
        )
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", "1")
    assert resolve_champion_version(client, REGISTERED_MODEL_NAME) == "1"

    report_path = tmp_path / "passing_report.json"
    report_path.write_text(
        json.dumps({
            "final_holdout_accessed": False,
            "comparison": {"accepted": True, "reasons": ["Improved MAE and WAPE"]},
            "decision": "ACCEPTED",
            "candidate_model_path": str(cand_path),
            "comparison_run_id": "cmp-1",
            "candidate_training_run_id": "trn-1",
            "incumbent_metrics": {"n": 4, "mae": 3.0, "rmse": 4.0, "wape_percent": 22.0},
            "candidate_metrics": {"n": 4, "mae": 2.4, "rmse": 3.5, "wape_percent": 18.0},
        }),
        encoding="utf-8",
    )

    decision = cc.promote_challenger_to_champion(
        report_path=report_path,
        approved=True,
        reviewer="ml-lead",
        rationale="Consistent 2021 validation improvement",
        tracking_uri=tracking_uri,
        governance_dir=tmp_path / "governance",
    )

    assert decision["previous_champion_version"] == "1"
    assert decision["new_champion_version"] == "2"
    assert resolve_champion_version(client, REGISTERED_MODEL_NAME) == "2"
    all_versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    assert {str(v.version) for v in all_versions} == {"1", "2"}

    rej_report = tmp_path / "rej_report.json"
    rej_report.write_text(json.dumps({"challenger_version": "2"}), encoding="utf-8")
    rej = cc.reject_challenger_candidate(
        report_path=rej_report,
        reviewer="ml-lead",
        rationale="Hold back candidate",
        tracking_uri=tracking_uri,
        governance_dir=tmp_path / "governance",
    )
    assert rej["action"] == "REJECTED_BY_REVIEWER"
    history = cc.load_governance_history(tmp_path / "governance")
    assert [h["action"] for h in history] == ["REJECTED_BY_REVIEWER", "PROMOTED_TO_CHAMPION"]
