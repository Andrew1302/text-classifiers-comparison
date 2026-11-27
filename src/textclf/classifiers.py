"""Classifier pipelines trained on top of the frozen embeddings."""

from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from textclf.config import SEED

CLASSIFIER_NAMES = ("logreg", "mlp")
CLASSIFIER_DISPLAY_NAMES = {"logreg": "LR", "mlp": "MLP"}

LOGREG_PARAMS = {
    "Cs": 10,
    "cv": StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
    "scoring": "f1_macro",
    "max_iter": 5000,
    "n_jobs": -1,
    "random_state": SEED,
}

MLP_PARAMS = {
    "hidden_layer_sizes": (256,),
    "activation": "relu",
    "solver": "adam",
    "alpha": 1e-3,
    "batch_size": 256,
    "learning_rate_init": 1e-3,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 10,
    "max_iter": 200,
    "random_state": SEED,
}


def build_classifier(name: str) -> Pipeline:
    """Return an unfitted StandardScaler + classifier pipeline for "logreg" or "mlp"."""
    if name == "logreg":
        classifier = LogisticRegressionCV(**LOGREG_PARAMS)
    elif name == "mlp":
        classifier = MLPClassifier(**MLP_PARAMS)
    else:
        raise ValueError(f"unknown classifier {name!r}; expected one of {CLASSIFIER_NAMES}")
    return Pipeline([("scaler", StandardScaler()), ("classifier", classifier)])


def training_summary(pipeline: Pipeline) -> dict:
    """Return the quantities chosen during training: C for logreg, epochs and early-stopping score for mlp."""
    classifier = pipeline.named_steps["classifier"]
    if isinstance(classifier, LogisticRegressionCV):
        return {"chosen_C": float(classifier.C_[0]), "n_iter": int(classifier.n_iter_.max())}
    return {"n_iter": int(classifier.n_iter_), "best_validation_score": float(classifier.best_validation_score_)}
