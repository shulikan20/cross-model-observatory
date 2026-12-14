import numpy as np

from experiments.p2_select_necessity import noise_like


def test_noise_is_norm_matched_per_position():
    rng = np.random.default_rng(0)
    own, mean = rng.standard_normal((3, 16)), rng.standard_normal((3, 16))
    n = noise_like(own, mean, rng)
    assert np.allclose(np.linalg.norm(n - own, axis=-1), np.linalg.norm(mean - own, axis=-1))
    assert not np.allclose(n, mean)


def test_comps_supports_gpt_neox():
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    from experiments.p2_kv_locus import comps
    m = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                         intermediate_size=64))
    c = comps(m, 1)
    assert set(c) == {"attn", "mlp"}
    out = {}
    h = c["attn"].register_forward_hook(lambda mod, i, o: out.setdefault("a", o))
    m(torch.tensor([[1, 2, 3]])); h.remove()
    assert out["a"].shape == (1, 3, 32)
