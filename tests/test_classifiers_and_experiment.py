import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from textclf.classifiers import CLASSIFIER_NAMES, build_classifier
from textclf.experiment import CrossValidationExperiment
from textclf.folds import make_folds


@pytest.fixture(scope="module")
def separable_problem() -> tuple[np.ndarray, pd.Series]:
    rng = np.random.default_rng(0)
    labels = pd.Series(rng.random(600) < 0.44, index=pd.Index(np.arange(600) + 100, name="row_id")).astype(int)
    features = rng.normal(size=(600, 16)) * 5 + 3
    features[:, 0] = 100 + 6 * labels.to_numpy() + rng.normal(size=600)
    return features, labels


@pytest.mark.parametrize("name", CLASSIFIER_NAMES)
def test_pipeline_scales_inside_and_fits_separable_problem(name, separable_problem):
    features, labels = separable_problem
    pipeline = build_classifier(name)
    assert isinstance(pipeline.steps[0][1], StandardScaler)
    pipeline.fit(features, labels)
    assert pipeline.score(features, labels) > 0.95


def test_unknown_classifier_raises():
    with pytest.raises(ValueError, match="unknown classifier"):
        build_classifier("svm")


@pytest.mark.parametrize("name", CLASSIFIER_NAMES)
def test_out_of_fold_predictions_cover_every_row_once_and_cache_is_reused(name, separable_problem, tmp_path):
    features, labels = separable_problem
    fold = make_folds(labels, 5, 42)
    first = CrossValidationExperiment("synthetic", name, features, labels, fold, tmp_path, force=False).run()
    assert sorted(first.out_of_fold["row_id"]) == sorted(labels.index)
    assert first.out_of_fold.set_index("row_id")["fold"].sort_index().equals(fold.sort_index())
    assert len(list(tmp_path.glob("*.joblib"))) == 5

    modification_times = {path: path.stat().st_mtime_ns for path in tmp_path.glob("*.joblib")}
    second = CrossValidationExperiment("synthetic", name, features, labels, fold, tmp_path, force=False).run()
    assert modification_times == {path: path.stat().st_mtime_ns for path in tmp_path.glob("*.joblib")}
    pd.testing.assert_frame_equal(first.per_fold, second.per_fold)
    pd.testing.assert_frame_equal(first.out_of_fold, second.out_of_fold)


def test_cached_model_trained_on_other_rows_raises(separable_problem, tmp_path):
    features, labels = separable_problem
    CrossValidationExperiment("synthetic", "logreg", features, labels, make_folds(labels, 5, 42), tmp_path, False).run()
    with pytest.raises(ValueError, match="FORCE_RECOMPUTE"):
        CrossValidationExperiment(
            "synthetic", "logreg", features, labels, make_folds(labels, 5, 7), tmp_path, False
        ).run()


def test_cached_model_fitted_on_other_features_raises(separable_problem, tmp_path):
    features, labels = separable_problem
    fold = make_folds(labels, 5, 42)
    CrossValidationExperiment("synthetic", "mlp", features, labels, fold, tmp_path, False).run()
    with pytest.raises(ValueError, match="FORCE_RECOMPUTE"):
        CrossValidationExperiment("synthetic", "mlp", features * 2, labels, fold, tmp_path, False).run()
