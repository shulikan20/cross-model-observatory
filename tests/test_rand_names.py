"""H-084: seeded random-init model names; 'rand:<base>' must keep its original seed."""
from lab import models


def test_rand_names():
    assert models.resolve("rand:qwen1.5b")[2] is True
    assert models.rand_seed("rand:qwen1.5b") == models.RANDOM_SEED
    assert models.resolve("rand3:qwen1.5b")[2] is True
    assert models.rand_seed("rand3:qwen1.5b") == models.RANDOM_SEED + 3
    assert models.resolve("qwen1.5b")[2] is False
    assert models.resolve("qwen1.5b")[0] == models.resolve("rand2:qwen1.5b")[0]
