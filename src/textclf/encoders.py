"""Frozen Transformer encoders that map each text to one vector."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from huggingface_hub import try_to_load_from_cache
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from textclf.config import EncoderSpec
from textclf.data import text_fingerprint

POOLING = "mean of last_hidden_state over tokens with attention_mask == 1"
MAX_LENGTH_CANDIDATES = (128, 256, 512)
MAX_TRUNCATED_FRACTION = 0.01


def token_lengths(tokenizer: PreTrainedTokenizerBase, texts: list[str]) -> np.ndarray:
    """Return the number of tokens of each text, special tokens included, without truncation."""
    input_ids = tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]
    return np.array([len(ids) for ids in input_ids])


def token_lengths_by_encoder(specs: tuple[EncoderSpec, ...], texts: list[str]) -> dict[str, np.ndarray]:
    """Return the token lengths of the texts under each encoder's tokenizer."""
    return {spec.slug: token_lengths(AutoTokenizer.from_pretrained(spec.hf_id), texts) for spec in specs}


def choose_max_length(lengths_by_encoder: dict[str, np.ndarray]) -> int:
    """Return the smallest candidate length that truncates at most 1% of the texts for every tokenizer."""
    for max_length in MAX_LENGTH_CANDIDATES:
        if all((lengths > max_length).mean() <= MAX_TRUNCATED_FRACTION for lengths in lengths_by_encoder.values()):
            return max_length
    return MAX_LENGTH_CANDIDATES[-1]


def token_length_table(lengths_by_encoder: dict[str, np.ndarray], max_length: int) -> pd.DataFrame:
    """Summarize the token length distribution and the truncation rate at max_length per encoder."""
    rows = {
        slug: {
            "mean": lengths.mean(),
            "median": np.median(lengths),
            "p99": np.percentile(lengths, 99),
            "max": lengths.max(),
            f"truncated_at_{max_length} (%)": 100 * (lengths > max_length).mean(),
        }
        for slug, lengths in lengths_by_encoder.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("encoder")


class FrozenEncoder:
    """A pretrained encoder in inference mode that returns one mean-pooled vector per text."""

    def __init__(self, spec: EncoderSpec, device: str, max_length: int, batch_size: int):
        self.spec = spec
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
        self.model = AutoModel.from_pretrained(spec.hf_id, dtype=torch.float32).to(device).eval()
        self.model.requires_grad_(False)

    @property
    def commit_hash(self) -> str:
        """Return the Hub commit of the loaded files (the name of their snapshot folder)."""
        config_path = try_to_load_from_cache(self.spec.hf_id, "config.json")
        if not isinstance(config_path, str):
            raise RuntimeError(f"{self.spec.hf_id}: config.json is not in the Hugging Face cache")
        return Path(config_path).parent.name

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts in batches of similar length and return the vectors in the input order."""
        order = np.argsort(token_lengths(self.tokenizer, texts), kind="stable")
        vectors = np.full((len(texts), self.model.config.hidden_size), np.nan, dtype=np.float32)
        for start in range(0, len(texts), self.batch_size):
            positions = order[start : start + self.batch_size]
            vectors[positions] = self._encode_batch([texts[position] for position in positions])
        if not np.isfinite(vectors).all():
            raise RuntimeError(f"{self.spec.slug}: non-finite or missing vectors after encoding")
        return vectors

    @torch.inference_mode()
    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.device)
        with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            hidden_states = self.model(**batch).last_hidden_state.float()
        mask = batch["attention_mask"].unsqueeze(-1).float()
        return ((hidden_states * mask).sum(dim=1) / mask.sum(dim=1)).cpu().numpy()


def load_or_encode(
    spec: EncoderSpec,
    texts: pd.Series,
    embeddings_dir: Path,
    device: str,
    max_length: int,
    batch_size: int,
    force: bool,
) -> tuple[np.ndarray, dict]:
    """Return the cached embeddings of the texts, encoding and caching them when absent or forced."""
    array_path = embeddings_dir / f"{spec.slug}.npy"
    metadata_path = embeddings_dir / f"{spec.slug}.json"
    fingerprint = text_fingerprint(texts)
    if array_path.exists() and metadata_path.exists() and not force:
        metadata = json.loads(metadata_path.read_text())
        expected = {"hf_id": spec.hf_id, "pooling": POOLING, "max_length": max_length, "text_sha256": fingerprint}
        if any(metadata[key] != value for key, value in expected.items()):
            raise ValueError(f"{array_path} was built from other texts or settings; rerun with FORCE_RECOMPUTE")
        embeddings = np.load(array_path)
        if embeddings.shape[0] != len(texts):
            raise ValueError(f"{array_path}: {embeddings.shape[0]} rows, expected {len(texts)}")
        return embeddings, metadata

    encoder = FrozenEncoder(spec, device, max_length, batch_size)
    start = time.perf_counter()
    embeddings = encoder.encode(texts.tolist())
    metadata = {
        "slug": spec.slug,
        "hf_id": spec.hf_id,
        "commit_hash": encoder.commit_hash,
        "pooling": POOLING,
        "max_length": max_length,
        "batch_size": batch_size,
        "device": device,
        "n_texts": len(texts),
        "dimension": embeddings.shape[1],
        "text_sha256": fingerprint,
        "encode_seconds": round(time.perf_counter() - start, 1),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    np.save(array_path, embeddings)
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return embeddings, metadata
