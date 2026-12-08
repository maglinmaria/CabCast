import numpy as np
import pytest

from src.models.register_model import (
    FEATURE_COLUMNS,
    _validate_evaluation,
    build_contract,
    build_provenance_metadata,
    load_and_verify_model,
)


def _evaluation():
    return {
        "rows_scored": 2_321_400,
        "model_retrained_or_tuned_on_test": False,
        "overall": {"lightgbm": {"n": 2_321_400, "mae": 3.238827696847352,
                                   "rmse": 11.45306122367777, "wape_percent": 20.18369314387548}},
    }


def test_registration_metrics_are_checked_and_logged_with_full_precision():
    assert _validate_evaluation(_evaluation()) == {
        "final_2022_mae": 3.238827696847352,
        "final_2022_rmse": 11.45306122367777,
        "final_2022_wape_percent": 20.18369314387548,
        "final_2022_rows": 2_321_400.0,
    }
    bad = _evaluation()
    bad["rows_scored"] = 12
    with pytest.raises(ValueError, match="row count"):
        _validate_evaluation(bad)


def test_contract_documents_feature_order_and_unknown_serving_schema():
    contract = build_contract({"mlflow": "3.18.0", "lightgbm": "4.7.0"})
    assert contract["input_feature_order"] == FEATURE_COLUMNS
    assert contract["signature"] is None
    assert "not established" in contract["signature_status"]
    assert contract["runtime_dependencies"]["lightgbm"] == "4.7.0"


def test_registration_metadata_links_original_run_report_and_artifact():
    tags, model_metadata = build_provenance_metadata("abc123", "final_report.md")
    assert tags["cabcast.source_run_id"] == "93ab2e0a522949c892af67ebf8315098"
    assert tags["cabcast.final_evaluation"] == "final_report.md"
    assert tags["cabcast.model_artifact_sha256"] == "abc123"
    assert model_metadata["source_run_id"] == tags["cabcast.source_run_id"]
    assert model_metadata["feature_contract"] == "contract/feature_input_contract.json"


def test_models_uri_loader_checks_feature_order_and_nonnegative_predictions(monkeypatch):
    import sys
    import types

    class FakeBooster:
        def feature_name(self):
            return FEATURE_COLUMNS

        def predict(self, frame):
            assert list(frame.columns) == FEATURE_COLUMNS
            return np.array([0.0, 2.5])

    mlflow_module = types.ModuleType("mlflow")
    lightgbm_module = types.ModuleType("mlflow.lightgbm")
    lightgbm_module.load_model = lambda uri: FakeBooster()
    mlflow_module.lightgbm = lightgbm_module
    monkeypatch.setitem(sys.modules, "mlflow", mlflow_module)
    monkeypatch.setitem(sys.modules, "mlflow.lightgbm", lightgbm_module)
    sample = {name: [0.0, 1.0] for name in FEATURE_COLUMNS}
    result = load_and_verify_model("models:/CabCast_Demand_Forecaster/1", sample)
    assert result["all_nonnegative_finite"] is True
    assert result["predictions"] == [0.0, 2.5]

    class NegativeBooster(FakeBooster):
        def predict(self, frame):
            return np.array([-0.1, 1.0])

    lightgbm_module.load_model = lambda uri: NegativeBooster()
    with pytest.raises(ValueError, match="invalid predictions"):
        load_and_verify_model("models:/CabCast_Demand_Forecaster/1", sample)
