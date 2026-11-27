"""Experiment constants, encoder specifications and output paths."""

from dataclasses import dataclass
from pathlib import Path

import torch

SEED = 42
N_FOLDS = 5
SMOKE_SAMPLE_SIZE = 600
CLASS_NAMES = ("Não tóxico", "Tóxico")


@dataclass(frozen=True)
class EncoderSpec:
    slug: str
    hf_id: str
    display_name: str


ENCODERS = (
    EncoderSpec("bertimbau", "neuralmind/bert-base-portuguese-cased", "BERTimbau"),
    EncoderSpec("mbert", "google-bert/bert-base-multilingual-cased", "mBERT"),
    EncoderSpec("xlmr", "FacebookAI/xlm-roberta-base", "XLM-R"),
)

DISPLAY_NAMES = {**{spec.slug: spec.display_name for spec in ENCODERS}, "logreg": "LR", "mlp": "MLP"}


@dataclass(frozen=True)
class Paths:
    base_dir: Path
    smoke: bool = False

    @property
    def data_dir(self) -> Path:
        return self.base_dir / "data"

    @property
    def artifacts_dir(self) -> Path:
        return self.base_dir / ("artifacts_smoke" if self.smoke else "artifacts")

    @property
    def folds_file(self) -> Path:
        return self.artifacts_dir / "folds.csv"

    @property
    def embeddings_dir(self) -> Path:
        return self.artifacts_dir / "embeddings"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def results_dir(self) -> Path:
        return self.artifacts_dir / "results"

    @property
    def images_dir(self) -> Path:
        return self.artifacts_dir / "images" if self.smoke else self.base_dir / "images"


def default_device() -> str:
    """Return "cuda" when a GPU is available, otherwise "cpu"."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_batch_size(device: str) -> int:
    """Return the encoding batch size for the device."""
    return 64 if device == "cuda" else 32
