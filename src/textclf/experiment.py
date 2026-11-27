"""Cross-validation of one (encoder, classifier) configuration over the shared folds."""

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from textclf.classifiers import build_classifier, training_summary
from textclf.folds import folds_fingerprint
from textclf.metrics import CONFIGURATION_COLUMNS, consolidated_table, export_table, fold_metrics, fold_table, summarize


@dataclass
class ExperimentResult:
    per_fold: pd.DataFrame
    out_of_fold: pd.DataFrame


class CrossValidationExperiment:
    """Fits (or reloads) one pipeline per outer fold and predicts that fold's validation rows."""

    def __init__(
        self,
        encoder_slug: str,
        classifier_name: str,
        features: np.ndarray,
        labels: pd.Series,
        fold: pd.Series,
        models_dir: Path,
        force: bool,
    ):
        if len(features) != len(labels) or not labels.index.equals(fold.index):
            raise ValueError("features, labels and folds must describe the same rows in the same order")
        self.encoder_slug = encoder_slug
        self.classifier_name = classifier_name
        self.features = features
        self.labels = labels
        self.fold = fold
        self.models_dir = models_dir
        self.force = force

    def model_path(self, fold_number: int) -> Path:
        return self.models_dir / f"{self.encoder_slug}__{self.classifier_name}__fold{fold_number}.joblib"

    def run(self) -> ExperimentResult:
        """Return per-fold metrics and the out-of-fold prediction of every row."""
        y = self.labels.to_numpy()
        fold_rows, prediction_frames = [], []
        for fold_number in sorted(self.fold.unique()):
            is_validation = (self.fold == fold_number).to_numpy()
            fitted = self._load_or_fit(fold_number, ~is_validation)
            pipeline = fitted["pipeline"]
            y_pred = pipeline.predict(self.features[is_validation])
            toxic_probability = pipeline.predict_proba(self.features[is_validation])[:, 1]
            fold_rows.append(
                {
                    "fold": fold_number,
                    **fold_metrics(y[is_validation], y_pred),
                    "fit_seconds": fitted["fit_seconds"],
                    **training_summary(pipeline),
                }
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "row_id": self.labels.index[is_validation],
                        "fold": fold_number,
                        "y_true": y[is_validation],
                        "y_pred": y_pred,
                        "toxic_probability": toxic_probability,
                    }
                )
            )
        configuration = {"encoder": self.encoder_slug, "classifier": self.classifier_name}
        per_fold = pd.DataFrame(fold_rows).assign(**configuration, folds_sha256=folds_fingerprint(self.fold))
        out_of_fold = pd.concat(prediction_frames, ignore_index=True).assign(**configuration)
        return ExperimentResult(
            per_fold=per_fold[CONFIGURATION_COLUMNS + list(per_fold.columns.drop(CONFIGURATION_COLUMNS))],
            out_of_fold=out_of_fold[CONFIGURATION_COLUMNS + list(out_of_fold.columns.drop(CONFIGURATION_COLUMNS))],
        )

    def _load_or_fit(self, fold_number: int, is_training: np.ndarray) -> dict:
        path = self.model_path(fold_number)
        pipeline = build_classifier(self.classifier_name)
        fingerprint = self._training_fingerprint(is_training, pipeline)
        if path.exists() and not self.force:
            fitted = joblib.load(path)
            if fitted["training_fingerprint"] != fingerprint:
                raise ValueError(f"{path} was fitted on other data or settings; rerun with FORCE_RECOMPUTE")
            return fitted
        start = time.perf_counter()
        pipeline.fit(self.features[is_training], self.labels.to_numpy()[is_training])
        fitted = {
            "pipeline": pipeline,
            "fit_seconds": round(time.perf_counter() - start, 2),
            "training_fingerprint": fingerprint,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted, path)
        return fitted

    def _training_fingerprint(self, is_training: np.ndarray, pipeline: Pipeline) -> str:
        """Hash of the training rows, their features and labels, and the unfitted pipeline's settings."""
        digest = hashlib.sha256()
        digest.update(self.labels.index[is_training].to_numpy().tobytes())
        digest.update(np.ascontiguousarray(self.features[is_training]).tobytes())
        digest.update(self.labels.to_numpy()[is_training].tobytes())
        digest.update(repr(pipeline.get_params(deep=True)).encode())
        return digest.hexdigest()


def save_results(results: list[ExperimentResult], results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Write per-fold metrics, out-of-fold predictions, the summary and the tables, and return the three frames."""
    per_fold = pd.concat([result.per_fold for result in results], ignore_index=True)
    out_of_fold = pd.concat([result.out_of_fold for result in results], ignore_index=True)
    summary = summarize(per_fold)
    results_dir.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(results_dir / "per_fold.csv", index=False)
    out_of_fold.to_csv(results_dir / "oof_predictions.csv", index=False)
    summary.to_csv(results_dir / "summary.csv")
    export_table(consolidated_table(summary), results_dir / "tables" / "consolidated")
    for (encoder, classifier), configuration_folds in per_fold.groupby(CONFIGURATION_COLUMNS, sort=False):
        table_stem = results_dir / "tables" / f"per_fold__{encoder}__{classifier}"
        export_table(fold_table(configuration_folds).round(4), table_stem)
    return per_fold, out_of_fold, summary


def training_diagnostics(per_fold: pd.DataFrame, classifier: str) -> pd.DataFrame:
    """Per encoder, what training chose for one classifier: C and lbfgs iterations (logreg) or epochs (mlp)."""
    rows = per_fold[per_fold["classifier"] == classifier]
    grouped = rows.groupby("encoder", sort=False)
    if classifier == "logreg":
        diagnostics = pd.DataFrame(
            {
                "C_per_fold": grouped["chosen_C"].agg(lambda values: ", ".join(f"{c:.3g}" for c in values)),
                "max_lbfgs_iterations": grouped["n_iter"].max(),
            }
        )
    else:
        diagnostics = pd.DataFrame(
            {
                "epochs_per_fold": grouped["n_iter"].agg(lambda values: ", ".join(str(n) for n in values)),
                "early_stopping_accuracy_mean": grouped["best_validation_score"].mean(),
            }
        )
    diagnostics["fit_seconds_5_folds"] = grouped["fit_seconds"].sum()
    return diagnostics
