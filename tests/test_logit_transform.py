"""D-046: last_logprobs must apply the model's own post-unembedding transform."""
import types

import torch

from experiments.p2_rule_locus import _logit_transform


def _m(**kw):
    return types.SimpleNamespace(config=types.SimpleNamespace(**kw))


def test_noop_without_fields():
    z = torch.randn(3, 10) * 40
    assert torch.equal(_logit_transform(_m(), z), z)
    assert torch.equal(_logit_transform(_m(final_logit_softcapping=None, logits_scaling=1.0), z), z)


def test_gemma_softcap_matches_reference():
    z = torch.randn(3, 10) * 40
    out = _logit_transform(_m(final_logit_softcapping=30.0), z)
    assert torch.allclose(out, 30.0 * torch.tanh(z / 30.0))
    assert out.abs().max() <= 30.0
    assert torch.equal(out.argmax(-1), z.argmax(-1))  # monotone: argmax unchanged


def test_granite_scaling():
    z = torch.randn(2, 5)
    assert torch.allclose(_logit_transform(_m(logits_scaling=8.0), z), z / 8.0)
