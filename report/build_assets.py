"""Write the report's LaTeX tables and Portuguese confusion-matrix figure from artifacts/results."""

from pathlib import Path

import matplotlib
import pandas as pd

from textclf.plots import plot_confusion_matrix_grid

RESULTS_DIR = Path(__file__).parents[1] / "artifacts" / "results"
TABLES_DIR = Path(__file__).parent / "tables"
FIGURES_DIR = Path(__file__).parent / "figures"
METRICS = ["accuracy", "precision", "recall", "f1", "f1_macro"]
NAMES = {"bertimbau": "BERTimbau", "mbert": "mBERT", "xlmr": "XLM-R", "logreg": "LR", "mlp": "MLP"}
HEADER = r"Acurácia & Precisão & Sensibilidade & F1 & F1 macro \\"


def number(value: float) -> str:
    return f"{value:.3f}".replace(".", "{,}")


def consolidated(summary: pd.DataFrame) -> str:
    best = {metric: summary[f"{metric}_mean"].max() for metric in METRICS}
    lines = [r"\begin{tabular}{ll" + "c" * len(METRICS) + "}", r"\toprule", r"Encoder & Classif. & " + HEADER]
    lines.append(r"\midrule")
    for _, row in summary.iterrows():
        cells = []
        for metric in METRICS:
            cell = f"{number(row[f'{metric}_mean'])} $\\pm$ {number(row[f'{metric}_std'])}"
            cells.append(rf"\textbf{{{cell}}}" if row[f"{metric}_mean"] == best[metric] else cell)
        lines.append(f"{NAMES[row['encoder']]} & {NAMES[row['classifier']]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def per_fold(folds: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{llc" + "c" * len(METRICS) + "}", r"\toprule", r"Encoder & Classif. & Fold & " + HEADER]
    for (encoder, classifier), configuration in folds.groupby(["encoder", "classifier"], sort=False):
        lines.append(r"\midrule")
        values = configuration.set_index("fold")[METRICS]
        rows = [(str(fold), values.loc[fold]) for fold in values.index]
        rows += [("média", values.mean()), ("dp", values.std(ddof=1))]
        for index, (label, row) in enumerate(rows):
            prefix = f"{NAMES[encoder]} & {NAMES[classifier]}" if index == 0 else "&"
            lines.append(f"{prefix} & {label} & " + " & ".join(number(row[m]) for m in METRICS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    TABLES_DIR.mkdir(exist_ok=True)
    summary = pd.read_csv(RESULTS_DIR / "summary.csv")
    folds = pd.read_csv(RESULTS_DIR / "per_fold.csv")
    (TABLES_DIR / "consolidated.tex").write_text(consolidated(summary), encoding="utf-8")
    (TABLES_DIR / "per_fold.tex").write_text(per_fold(folds), encoding="utf-8")

    matplotlib.use("Agg")
    figure = plot_confusion_matrix_grid(pd.read_csv(RESULTS_DIR / "oof_predictions.csv"))
    figure.suptitle("")
    for axis in figure.axes:
        axis.set_xlabel("Classe predita")
        axis.set_ylabel("Classe verdadeira")
    figure.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    figure.savefig(FIGURES_DIR / "confusion_matrices.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
