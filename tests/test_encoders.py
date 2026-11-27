import numpy as np
import pandas as pd
import pytest

from textclf import encoders
from textclf.config import ENCODERS, EncoderSpec
from textclf.encoders import FrozenEncoder, choose_max_length, load_or_encode

TINY_ENCODERS = [
    EncoderSpec("tiny_bert", "hf-internal-testing/tiny-random-bert", "tiny BERT"),
    EncoderSpec("tiny_xlmr", "optimum-intel-internal-testing/tiny-random-xlm-roberta", "tiny XLM-R"),
]
TEXTS = [
    "oi",
    "@user isso é um absurdo completo, que vergonha",
    "rt @user o cara adultera dados e ainda quer ficar no governo? https://t.co/abc",
    "bom dia",
    "eu to chorando vei",
]


@pytest.fixture(params=TINY_ENCODERS, ids=lambda spec: spec.slug)
def tiny_encoder(request) -> FrozenEncoder:
    return FrozenEncoder(request.param, device="cpu", max_length=64, batch_size=2)


def test_model_is_frozen_in_eval_mode(tiny_encoder):
    assert not tiny_encoder.model.training
    assert not any(parameter.requires_grad for parameter in tiny_encoder.model.parameters())


def test_text_alone_equals_text_inside_padded_batch(tiny_encoder):
    tiny_encoder.batch_size = len(TEXTS)
    in_batch = tiny_encoder.encode(TEXTS)
    alone = tiny_encoder.encode(["oi"])
    np.testing.assert_allclose(alone[0], in_batch[0], atol=1e-5)


def test_output_order_equals_input_order(tiny_encoder):
    batched = tiny_encoder.encode(TEXTS)
    one_by_one = np.vstack([tiny_encoder.encode([text]) for text in TEXTS])
    np.testing.assert_allclose(batched, one_by_one, atol=1e-5)
    assert batched.dtype == np.float32
    assert batched.shape == (len(TEXTS), tiny_encoder.model.config.hidden_size)


def test_choose_max_length_follows_one_percent_rule():
    assert choose_max_length({"a": np.array([10] * 99 + [200]), "b": np.array([50] * 100)}) == 128
    assert choose_max_length({"a": np.array([10] * 98 + [200, 200])}) == 256
    assert choose_max_length({"a": np.array([600] * 10)}) == 512


def test_cache_round_trip_does_not_reload_the_model(tmp_path, monkeypatch):
    texts = pd.Series(TEXTS)
    spec = TINY_ENCODERS[0]
    first, first_metadata = load_or_encode(spec, texts, tmp_path, "cpu", 64, 2, force=False)
    monkeypatch.setattr(encoders, "FrozenEncoder", None)
    second, second_metadata = load_or_encode(spec, texts, tmp_path, "cpu", 64, 2, force=False)
    np.testing.assert_array_equal(first, second)
    assert first_metadata == second_metadata
    assert first_metadata["hf_id"] == spec.hf_id and first_metadata["commit_hash"]


def test_cache_built_from_other_texts_raises(tmp_path):
    spec = TINY_ENCODERS[0]
    load_or_encode(spec, pd.Series(TEXTS), tmp_path, "cpu", 64, 2, force=False)
    with pytest.raises(ValueError, match="FORCE_RECOMPUTE"):
        load_or_encode(spec, pd.Series(TEXTS[::-1]), tmp_path, "cpu", 64, 2, force=False)


@pytest.mark.slow
def test_bertimbau_returns_finite_768_dimensional_vectors():
    encoder = FrozenEncoder(ENCODERS[0], device="cpu", max_length=128, batch_size=32)
    vectors = encoder.encode(TEXTS[:3])
    assert vectors.shape == (3, 768)
    assert np.isfinite(vectors).all()
