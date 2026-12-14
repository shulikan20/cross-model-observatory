import numpy as np

from experiments.p2_select_necessity import noise_like


def test_noise_is_norm_matched_per_position():
    rng = np.random.default_rng(0)
    own, mean = rng.standard_normal((3, 16)), rng.standard_normal((3, 16))
    n = noise_like(own, mean, rng)
    assert np.allclose(np.linalg.norm(n - own, axis=-1), np.linalg.norm(mean - own, axis=-1))
    assert not np.allclose(n, mean)
