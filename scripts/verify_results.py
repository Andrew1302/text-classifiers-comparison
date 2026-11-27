"""Check the saved artifacts independently of textclf: folds, embeddings, metrics, models and baselines."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

CATEGORIES = ["homophobia", "obscene", "insult", "racism", "misogyny", "xenophobia"]
METRICS = ["accuracy", "precision", "recall", "f1", "f1_macro"]
LEAKAGE_FLAG_MACRO_F1 = 0.80
LOGREG_MAX_ITER = 5000
MLP_MAX_ITER = 200

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    print(f"{'PASS' if condition else 'FAIL'}  {message}")
    if not condition:
        failures.append(message)


def deduplicated_dataset(csv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    raw["label"] = (raw[CATEGORIES].sum(axis=1) > 0).astype(int)
    return raw.loc[~raw["text"].str.strip().duplicated(keep="first"), ["text", "label"]]


def texts_sha256(texts: pd.Series) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8") + b"\x00")
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data", type=Path, default=Path("data/ToLD-BR.csv"))
    parser.add_argument("--smoke", action="store_true", help="artifacts come from a sample of the data")
    args = parser.parse_args()

    dataset = deduplicated_dataset(args.data)
    folds = pd.read_csv(args.artifacts / "folds.csv", index_col="row_id")["fold"]
    per_fold = pd.read_csv(args.artifacts / "results" / "per_fold.csv")
    out_of_fold = pd.read_csv(args.artifacts / "results" / "oof_predictions.csv")

    print("== folds")
    if args.smoke:
        check(folds.index.isin(dataset.index).all(), "fold rows are rows of the deduplicated data")
    else:
        check(folds.index.equals(dataset.index), f"fold rows equal the {len(dataset)} deduplicated rows, same order")
    dataset = dataset.loc[folds.index]
    check(folds.index.is_unique and sorted(folds.unique()) == [1, 2, 3, 4, 5], "each row in exactly one of folds 1-5")
    toxic_ratio_gap = (dataset["label"].groupby(folds).mean() - dataset["label"].mean()).abs().max()
    check(toxic_ratio_gap < 0.01, f"toxic ratio per fold within 1 pp of the total (gap {100 * toxic_ratio_gap:.3f} pp)")
    folds_sha256 = hashlib.sha256("\n".join(f"{r},{f}" for r, f in folds.items()).encode()).hexdigest()
    check(set(per_fold["folds_sha256"]) == {folds_sha256}, "every configuration recorded the hash of folds.csv")

    print("== embeddings")
    embeddings = {}
    for metadata_path in sorted((args.artifacts / "embeddings").glob("*.json")):
        slug = metadata_path.stem
        metadata = json.loads(metadata_path.read_text())
        embeddings[slug] = np.load(metadata_path.with_suffix(".npy"))
        check(embeddings[slug].shape == (len(dataset), 768), f"{slug}: shape {embeddings[slug].shape}")
        check(bool(np.isfinite(embeddings[slug]).all()), f"{slug}: all values finite")
        check(metadata["text_sha256"] == texts_sha256(dataset["text"]), f"{slug}: text hash equals the current data")
    check(set(embeddings) == set(per_fold["encoder"]), f"embeddings for every encoder: {sorted(embeddings)}")

    print("== out-of-fold predictions and per-fold metrics")
    configurations = per_fold[["encoder", "classifier"]].drop_duplicates().itertuples(index=False)
    majority_predictions = np.zeros(len(dataset), dtype=int)
    baseline_accuracy = accuracy_score(dataset["label"], majority_predictions)
    baseline_macro_f1 = f1_score(dataset["label"], majority_predictions, average="macro")
    print(f"      majority-class baseline: accuracy {baseline_accuracy:.4f}, macro F1 {baseline_macro_f1:.4f}")
    for encoder, classifier in configurations:
        name = f"{encoder} + {classifier}"
        predictions = out_of_fold[(out_of_fold["encoder"] == encoder) & (out_of_fold["classifier"] == classifier)]
        predictions = predictions.set_index("row_id").loc[folds.index]
        check(len(predictions) == len(dataset), f"{name}: one prediction per row")
        check(predictions["fold"].equals(folds), f"{name}: prediction folds equal folds.csv")
        check(predictions["y_true"].equals(dataset["label"]), f"{name}: y_true equals the recomputed labels")
        recorded = per_fold[(per_fold["encoder"] == encoder) & (per_fold["classifier"] == classifier)].set_index("fold")
        largest_difference = 0.0
        for fold_number, fold_predictions in predictions.groupby("fold"):
            y_true, y_pred = fold_predictions["y_true"], fold_predictions["y_pred"]
            recomputed = {
                "accuracy": accuracy_score(y_true, y_pred),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
            }
            differences = [abs(recomputed[metric] - recorded.loc[fold_number, metric]) for metric in METRICS]
            largest_difference = max(largest_difference, *differences)
        check(largest_difference < 1e-12, f"{name}: per-fold metrics recomputed (max diff {largest_difference:.1e})")
        matrix = confusion_matrix(predictions["y_true"], predictions["y_pred"], labels=[0, 1])
        check(matrix.sum() == len(dataset), f"{name}: confusion matrix total {matrix.sum()} = N")
        mean_accuracy, mean_macro_f1 = recorded["accuracy"].mean(), recorded["f1_macro"].mean()
        check(
            mean_accuracy > baseline_accuracy and mean_macro_f1 > baseline_macro_f1,
            f"{name}: beats the majority baseline (accuracy {mean_accuracy:.4f}, macro F1 {mean_macro_f1:.4f})",
        )
        if mean_macro_f1 > LEAKAGE_FLAG_MACRO_F1:
            print(f"FLAG  {name}: macro F1 {mean_macro_f1:.4f} above {LEAKAGE_FLAG_MACRO_F1}; look for leakage")
        max_iter = LOGREG_MAX_ITER if classifier == "logreg" else MLP_MAX_ITER
        check(recorded["n_iter"].max() < max_iter, f"{name}: every fit stopped before max_iter={max_iter}")

        for fold_number in sorted(folds.unique()):
            fitted = joblib.load(args.artifacts / "models" / f"{encoder}__{classifier}__fold{fold_number}.joblib")
            is_validation = (folds == fold_number).to_numpy()
            features = embeddings[encoder][is_validation]
            fold_predictions = predictions[is_validation]
            scaler = fitted["pipeline"].named_steps["scaler"]
            training_features = embeddings[encoder][~is_validation]
            check(
                scaler.n_samples_seen_ == len(training_features)
                and np.allclose(scaler.mean_, training_features.mean(axis=0, dtype=np.float64)),
                f"{name} fold {fold_number}: scaler fitted on the {len(training_features)} training rows only",
            )
            same_labels = np.array_equal(fitted["pipeline"].predict(features), fold_predictions["y_pred"].to_numpy())
            same_probabilities = np.allclose(
                fitted["pipeline"].predict_proba(features)[:, 1], fold_predictions["toxic_probability"], atol=1e-12
            )
            check(
                same_labels and same_probabilities,
                f"{name} fold {fold_number}: reloaded model reproduces predictions",
            )

    print(f"\n{len(failures)} failed checks")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
