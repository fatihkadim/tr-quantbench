"""NLL hesabı: dolgu sonucu değiştirmemeli (PROTOCOL §7.3)."""

import math
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from src.eval.bpb import bpb, corpus_bpb
from src.eval.models import (
    _awq_cached_forward,
    cache_weights,
    check_attention,
    runtime_summary,
)
from src.eval.nll import score_ids


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    return LlamaForCausalLM(cfg).eval()


def test_batch_matches_single(tiny_model):
    seqs = [[1, 5, 9, 13], [1, 7, 7, 2, 40, 41, 42, 3, 8], [1, 60], [1, 11, 12, 13, 14, 15]]
    batched = score_ids(tiny_model, seqs, pad_id=0)
    for seq, b in zip(seqs, batched):
        (single,) = score_ids(tiny_model, [seq], pad_id=0)
        assert b.n_tokens == single.n_tokens == len(seq) - 1
        assert b.nll_nat == pytest.approx(single.nll_nat, abs=1e-4)


def test_pad_id_does_not_matter(tiny_model):
    seqs = [[1, 5, 9], [1, 7, 7, 2, 40, 41]]
    a = score_ids(tiny_model, seqs, pad_id=0)
    b = score_ids(tiny_model, seqs, pad_id=96)
    assert [x.nll_nat for x in a] == pytest.approx([x.nll_nat for x in b], abs=1e-5)


def test_bpb():
    assert bpb(math.log(2) * 8, 8) == pytest.approx(1.0)
    rows = [{"nll_nat": math.log(2) * 10, "n_bytes": 5}, {"nll_nat": 0.0, "n_bytes": 5}]
    assert corpus_bpb(rows) == pytest.approx(1.0)


def test_attention_check(tiny_model):
    check_attention(tiny_model)
    assert runtime_summary(tiny_model) == {"attention": "sdpa", "rotary_dtype": ["torch.float32"]}
    eager = LlamaForCausalLM._from_config(tiny_model.config, attn_implementation="eager")
    with pytest.raises(RuntimeError):
        check_attention(eager)


def test_weight_cache_requires_quantized_layers(tiny_model):
    with pytest.raises(RuntimeError):
        cache_weights(tiny_model)


@pytest.mark.parametrize("bias", [False, True])
def test_awq_cached_forward_matches_library_formula(bias):
    """Önbellekli AWQ geçişi, kütüphanenin `x @ W + b` hesabıyla birebir aynı olmalı."""
    torch.manual_seed(0)
    layer = SimpleNamespace(out_features=24, bias=torch.randn(24, dtype=torch.bfloat16)
                            if bias else None)
    weight = torch.randn(16, 24, dtype=torch.bfloat16)
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    expected = torch.matmul(x.reshape(-1, 16), weight)
    if bias:
        expected = expected + layer.bias
    assert torch.equal(_awq_cached_forward(layer, weight, x), expected.reshape(2, 5, 24))
    with pytest.raises(TypeError):
        _awq_cached_forward(layer, weight, x.float())
