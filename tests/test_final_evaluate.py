import numpy as np
import pandas as pd
import pytest

from src.models.final_evaluate import _add_group_sums, _finalize, metric_summary


def test_final_metrics_calculate_mae_rmse_wape_and_skip_invalid_pairs():
    metrics = metric_summary([2, 4, 9, np.nan], [1, 6, np.inf, 100])
    assert metrics["n"] == 2
    assert metrics["mae"] == pytest.approx(1.5)
    assert metrics["rmse"] == pytest.approx(np.sqrt(2.5))
    assert metrics["wape_percent"] == pytest.approx(50.0)


def test_horizon_and_hour_groups_accumulate_weighted_metrics():
    store = {}
    _add_group_sums(
        store,
        keys=np.array([1, 1, 2]),
        actual=np.array([0.0, 2.0, 4.0]),
        model_pred=np.array([1.0, 1.0, 3.0]),
        baseline_pred=np.array([0.0, 3.0, 5.0]),
    )
    first_group = store[1]
    model = _finalize(first_group["lightgbm"])
    baseline = _finalize(first_group["168_hour_baseline"])
    assert model["n"] == baseline["n"] == 2
    assert model["mae"] == pytest.approx(1.0)
    assert baseline["mae"] == pytest.approx(0.5)


def test_metric_summary_rejects_mismatched_arrays():
    with pytest.raises(ValueError, match="matching shapes"):
        metric_summary([1, 2], [1])
