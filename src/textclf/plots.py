"""Figures: class distribution and confusion matrices of the out-of-fold predictions."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay

from textclf.classifiers import CLASSIFIER_DISPLAY_NAMES
from textclf.config import CLASS_NAMES, ENCODERS

ENCODER_DISPLAY_NAMES = {spec.slug: spec.display_name for spec in ENCODERS}


def plot_class_distribution(labels: pd.Series) -> Figure:
    """Bar chart of tweets per class, annotated with counts and percentages."""
    counts = labels.value_counts().reindex([0, 1])
    figure, axis = plt.subplots(figsize=(4.5, 3.2))
    bars = axis.bar(list(CLASS_NAMES), counts.to_numpy(), color=["#4c72b0", "#c44e52"])
    axis.bar_label(bars, labels=[f"{count:,} ({count / counts.sum():.1%})" for count in counts])
    axis.set_ylabel("Tweets")
    axis.set_ylim(0, counts.max() * 1.15)
    axis.set_title("Class distribution after deduplication")
    figure.tight_layout()
    return figure


def plot_confusion_matrix_grid(out_of_fold: pd.DataFrame) -> Figure:
    """2 x 3 grid of out-of-fold confusion matrices: rows are classifiers, columns are encoders."""
    classifiers = list(out_of_fold["classifier"].unique())
    encoders = list(out_of_fold["encoder"].unique())
    figure, axes = plt.subplots(len(classifiers), len(encoders), figsize=(4.2 * len(encoders), 3.8 * len(classifiers)))
    for row, classifier in enumerate(classifiers):
        for column, encoder in enumerate(encoders):
            predictions = out_of_fold[(out_of_fold["classifier"] == classifier) & (out_of_fold["encoder"] == encoder)]
            axis = axes[row, column]
            ConfusionMatrixDisplay.from_predictions(
                predictions["y_true"],
                predictions["y_pred"],
                labels=[0, 1],
                display_labels=list(CLASS_NAMES),
                cmap="Blues",
                values_format="d",
                colorbar=False,
                ax=axis,
            )
            axis.set_title(f"{ENCODER_DISPLAY_NAMES[encoder]} + {CLASSIFIER_DISPLAY_NAMES[classifier]}")
    figure.suptitle("Confusion matrices of the out-of-fold predictions (5-fold CV)")
    figure.tight_layout()
    return figure


def save_figure(figure: Figure, path: Path) -> None:
    """Save a figure as PNG, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
