import numpy as np
import pandas as pd
import pytest

from textclf.folds import fold_balance, folds_fingerprint, load_or_make_folds, make_folds


@pytest.fixture
def labels() -> pd.Series:
    rng = np.random.default_rng(0)
    return pd.Series(rng.random(1003) < 0.44, index=pd.Index(np.arange(1003) * 2, name="row_id")).astype(int)


def test_every_row_is_in_exactly_one_validation_fold(labels):
    fold = make_folds(labels, n_folds=5, seed=42)
    assert fold.index.equals(labels.index)
    assert sorted(fold.unique()) == [1, 2, 3, 4, 5]
    assert fold.value_counts().max() - fold.value_counts().min() <= 1


def test_folds_are_stratified_within_one_percentage_point(labels):
    balance = fold_balance(labels, make_folds(labels, n_folds=5, seed=42))
    assert (balance["toxic_ratio"] - labels.mean()).abs().max() < 0.01


def test_same_seed_gives_same_folds_and_other_seed_differs(labels):
    assert make_folds(labels, 5, 42).equals(make_folds(labels, 5, 42))
    assert not make_folds(labels, 5, 42).equals(make_folds(labels, 5, 7))


def test_reload_returns_saved_assignment(labels, tmp_path):
    folds_file = tmp_path / "folds.csv"
    saved = load_or_make_folds(labels, folds_file, 5, 42, force=False)
    reloaded = load_or_make_folds(labels, folds_file, 5, 7, force=False)
    assert reloaded.equals(saved)
    assert folds_fingerprint(reloaded) == folds_fingerprint(saved)


def test_reload_with_other_rows_raises(labels, tmp_path):
    folds_file = tmp_path / "folds.csv"
    load_or_make_folds(labels, folds_file, 5, 42, force=False)
    with pytest.raises(ValueError, match="does not match"):
        load_or_make_folds(labels.iloc[:-1], folds_file, 5, 42, force=False)
