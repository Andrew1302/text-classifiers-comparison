"""Per-fold metrics, their summary and the consolidated comparison table."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from textclf.config import DISPLAY_NAMES

METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "f1_macro")
CONFIGURATION_COLUMNS = ["encoder", "classifier"]
LEITE_2020_MACRO_F1 = {"BoW + AutoML": 0.74, "BR-BERT (fine-tuned)": 0.76, "M-BERT-BR (fine-tuned)": 0.75}


def fold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute accuracy, and precision, recall and F1 of the toxic class, plus macro F1."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def fold_table(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Return one configuration's metrics per fold followed by their mean and sample standard deviation."""
    by_fold = per_fold.set_index("fold")[list(METRIC_NAMES)]
    statistics = pd.DataFrame({"mean": by_fold.mean(), "std": by_fold.std(ddof=1)}).T
    return pd.concat([by_fold, statistics])


def summarize(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Return mean and sample standard deviation (ddof=1) of each metric per configuration."""
    grouped = per_fold.groupby(CONFIGURATION_COLUMNS, sort=False)[list(METRIC_NAMES)]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    ordered_columns = [f"{metric}_{statistic}" for metric in METRIC_NAMES for statistic in ("mean", "std")]
    return summary[ordered_columns]


def consolidated_table(summary: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    """Format the summary as "mean ± std" per metric, one row per configuration."""
    return pd.DataFrame(
        {
            metric: summary[f"{metric}_mean"].map(f"{{:.{decimals}f}}".format)
            + " ± "
            + summary[f"{metric}_std"].map(f"{{:.{decimals}f}}".format)
            for metric in METRIC_NAMES
        }
    )


def export_table(table: pd.DataFrame, path_stem: Path) -> None:
    """Write a table as Markdown and LaTeX next to each other."""
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    path_stem.with_suffix(".md").write_text(table.to_markdown() + "\n", encoding="utf-8")
    path_stem.with_suffix(".tex").write_text(table.to_latex(), encoding="utf-8")


def paper_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    """Place the macro F1 of each configuration next to the binary results of Leite et al. (2020)."""
    ours = pd.DataFrame(
        {
            "macro_f1": summary["f1_macro_mean"].to_numpy(),
            "evaluation": "5-fold CV, mean",
            "encoder": "frozen",
        },
        index=[f"{DISPLAY_NAMES[encoder]} + {DISPLAY_NAMES[classifier]}" for encoder, classifier in summary.index],
    )
    theirs = pd.DataFrame(
        {
            "macro_f1": list(LEITE_2020_MACRO_F1.values()),
            "evaluation": "80/10/10 split",
            "encoder": ["none", "fine-tuned", "fine-tuned"],
        },
        index=[f"Leite et al. (2020): {name}" for name in LEITE_2020_MACRO_F1],
    )
    return pd.concat([theirs, ours])
