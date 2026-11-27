import numpy as np
import pandas as pd
import pytest

from textclf.metrics import METRIC_NAMES, consolidated_table, fold_metrics, fold_table, summarize


def test_fold_metrics_match_hand_computed_example():
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    metrics = fold_metrics(y_true, y_pred)
    assert metrics["accuracy"] == pytest.approx(0.8)
    assert metrics["precision"] == pytest.approx(3 / 4)
    assert metrics["recall"] == pytest.approx(3 / 4)
    assert metrics["f1"] == pytest.approx(0.75)
    non_toxic_f1 = 2 * (5 / 6) * (5 / 6) / (5 / 6 + 5 / 6)
    assert metrics["f1_macro"] == pytest.approx((0.75 + non_toxic_f1) / 2)


def test_precision_is_zero_when_nothing_is_predicted_toxic():
    assert fold_metrics(np.array([1, 0]), np.array([0, 0]))["precision"] == 0


@pytest.fixture
def per_fold() -> pd.DataFrame:
    values = np.array([0.70, 0.72, 0.74, 0.76, 0.78])
    return pd.DataFrame(
        {"encoder": "e", "classifier": "c", "fold": [1, 2, 3, 4, 5], **{metric: values for metric in METRIC_NAMES}}
    )


def test_summarize_uses_sample_standard_deviation(per_fold):
    summary = summarize(per_fold)
    assert summary.loc[("e", "c"), "accuracy_mean"] == pytest.approx(0.74)
    assert summary.loc[("e", "c"), "accuracy_std"] == pytest.approx(np.std([0.70, 0.72, 0.74, 0.76, 0.78], ddof=1))


def test_fold_table_and_consolidated_table(per_fold):
    table = fold_table(per_fold)
    assert list(table.index) == [1, 2, 3, 4, 5, "mean", "std"]
    assert consolidated_table(summarize(per_fold)).loc[("e", "c"), "f1"] == "0.740 ± 0.032"
