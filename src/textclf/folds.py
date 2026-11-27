"""Stratified fold assignment shared by every configuration."""

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold


def make_folds(labels: pd.Series, n_folds: int, seed: int) -> pd.Series:
    """Assign each row (by row_id) to the validation fold 1..n_folds of a stratified split."""
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=labels.index, name="fold")
    for fold_number, (_, validation_positions) in enumerate(splitter.split(labels.to_numpy(), labels.to_numpy())):
        fold.iloc[validation_positions] = fold_number + 1
    return fold


def load_or_make_folds(labels: pd.Series, folds_file: Path, n_folds: int, seed: int, force: bool) -> pd.Series:
    """Read the saved fold assignment, or compute and save it when absent or forced."""
    if folds_file.exists() and not force:
        fold = pd.read_csv(folds_file, index_col="row_id")["fold"]
        if not fold.index.equals(labels.index):
            raise ValueError(f"{folds_file} does not match the current rows; rerun with FORCE_RECOMPUTE")
        return fold
    fold = make_folds(labels, n_folds, seed)
    folds_file.parent.mkdir(parents=True, exist_ok=True)
    fold.to_csv(folds_file, index_label="row_id")
    return fold


def folds_fingerprint(fold: pd.Series) -> str:
    """Return a sha256 identifying the fold assignment."""
    content = "\n".join(f"{row_id},{fold_number}" for row_id, fold_number in fold.items())
    return hashlib.sha256(content.encode()).hexdigest()


def fold_balance(labels: pd.Series, fold: pd.Series) -> pd.DataFrame:
    """Count rows and toxic ratio in each validation fold."""
    per_fold = labels.groupby(fold).agg(n_rows="size", n_toxic="sum")
    per_fold["toxic_ratio"] = (per_fold["n_toxic"] / per_fold["n_rows"]).round(4)
    per_fold.index.name = "fold"
    return per_fold
