"""Download, load and deduplicate the ToLD-Br dataset."""

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TOLDBR_COMMIT = "6b325d26a9d25b321a3e9ba98ef98832b56729f5"
TOLDBR_URL = f"https://raw.githubusercontent.com/JAugusto97/ToLD-Br/{TOLDBR_COMMIT}/ToLD-BR.csv"
TOLDBR_SHA256 = "a905b90d5886b9c80d737aa26c41dd29077155f23b9b857080634a78f8203c90"
TOLDBR_ROWS = 21_000
TOXICITY_CATEGORIES = ("homophobia", "obscene", "insult", "racism", "misogyny", "xenophobia")


@dataclass(frozen=True)
class DeduplicationReport:
    rows_before: int
    rows_removed: int
    duplicate_groups: int
    conflicting_groups: int

    @property
    def rows_after(self) -> int:
        return self.rows_before - self.rows_removed


def file_sha256(path: Path) -> str:
    """Return the hex sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_fingerprint(texts: pd.Series) -> str:
    """Return a sha256 identifying an ordered sequence of texts."""
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def download_toldbr(data_dir: Path) -> Path:
    """Download ToLD-BR.csv at the pinned commit unless a verified copy exists."""
    csv_path = data_dir / "ToLD-BR.csv"
    if not csv_path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TOLDBR_URL, csv_path)
    actual_sha256 = file_sha256(csv_path)
    if actual_sha256 != TOLDBR_SHA256:
        raise ValueError(f"{csv_path}: sha256 {actual_sha256} != expected {TOLDBR_SHA256}")
    (data_dir / "ToLD-BR.csv.sha256").write_text(f"{TOLDBR_SHA256}  ToLD-BR.csv\n")
    return csv_path


def binary_labels(annotations: pd.DataFrame) -> pd.Series:
    """Label a tweet toxic (1) when any annotator flagged any category."""
    return (annotations[list(TOXICITY_CATEGORIES)].sum(axis=1) > 0).astype(int).rename("label")


def load_toldbr(csv_path: Path) -> pd.DataFrame:
    """Load the CSV as a frame with columns text and label, indexed by the original row number."""
    annotations = pd.read_csv(csv_path)
    if len(annotations) != TOLDBR_ROWS:
        raise ValueError(f"{csv_path}: {len(annotations)} rows, expected {TOLDBR_ROWS}")
    if annotations["text"].isna().any():
        raise ValueError(f"{csv_path}: empty text in rows {annotations.index[annotations['text'].isna()].tolist()}")
    dataset = pd.DataFrame({"text": annotations["text"], "label": binary_labels(annotations)})
    dataset.index.name = "row_id"
    return dataset


def deduplicate(dataset: pd.DataFrame) -> tuple[pd.DataFrame, DeduplicationReport]:
    """Drop repeated texts (compared after strip), keeping the first occurrence."""
    stripped_text = dataset["text"].str.strip()
    is_repeated = stripped_text.duplicated(keep="first")
    in_duplicate_group = stripped_text.duplicated(keep=False)
    labels_per_group = dataset.loc[in_duplicate_group, "label"].groupby(stripped_text[in_duplicate_group]).nunique()
    report = DeduplicationReport(
        rows_before=len(dataset),
        rows_removed=int(is_repeated.sum()),
        duplicate_groups=len(labels_per_group),
        conflicting_groups=int((labels_per_group > 1).sum()),
    )
    return dataset.loc[~is_repeated], report


def stratified_sample(dataset: pd.DataFrame, n_rows: int, seed: int) -> pd.DataFrame:
    """Return n_rows rows with the class ratio of the full dataset, in the original order."""
    sample, _ = train_test_split(dataset, train_size=n_rows, stratify=dataset["label"], random_state=seed)
    return sample.sort_index()


def class_counts(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Count tweets, toxic tweets and the toxic ratio of each named version of the dataset."""
    rows = {
        name: {"tweets": len(dataset), "toxic": int(dataset["label"].sum()), "toxic_ratio": dataset["label"].mean()}
        for name, dataset in datasets.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index").round(3)
