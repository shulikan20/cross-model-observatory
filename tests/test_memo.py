import numpy as np
import pytest

from lab import memo


def test_key_sensitive_to_every_part(tmp_path, monkeypatch):
    base = ("run_patched", "m", 7, ["a b"], [3], np.zeros((1, 4), np.float32))
    k0 = memo.key(*base)
    assert memo.key(*base) == k0
    v = np.zeros((1, 4), np.float32)
    v[0, 2] = 1e-6
    for alt in [("run_patched", "m", 8, ["a b"], [3], base[5]), ("run_patched", "m", 7, ["a c"], [3], base[5]),
                ("run_patched", "m", 7, ["a b"], [2], base[5]), ("run_patched", "m", 7, ["a b"], [3], v)]:
        assert memo.key(*alt) != k0


def test_save_load_roundtrip_and_disable(tmp_path, monkeypatch):
    monkeypatch.setattr(memo, "MEMO_DIR", str(tmp_path))
    k = memo.key("x")
    assert memo.load(k) is None
    memo.save(k, [" Paris", " Rome"])
    assert memo.load(k) == [" Paris", " Rome"]
    monkeypatch.setenv("LAB_MEMO", "0")
    assert memo.load(k) is None


def test_corrupt_checkpoint_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(memo, "MEMO_DIR", str(tmp_path))
    k = memo.key("y")
    memo.save(k, ["ok"])
    with open(memo._path(k), "w") as f:
        f.write('["trunc')
    assert memo.load(k) is None


@pytest.mark.model
def test_run_patched_resume_identical(tmp_path, monkeypatch):
    """Second call loads every batch from checkpoints (no decoding) and returns identical output."""
    from lab import models, swaps
    monkeypatch.setattr(memo, "MEMO_DIR", str(tmp_path))
    model, tok = models.load("qwen1.5b")
    prompts = ["The Eiffel Tower is located in the city of", "Toyota was founded in the country of",
               "The capital of Italy is"]
    pos = [3, 1, 4]
    rng = np.random.default_rng(0)
    vecs = [None, rng.normal(size=model.config.hidden_size) * 10, None]
    h1, _, c1 = swaps.run_patched(model, tok, prompts, pos, vecs, 5, ["Paris", "Japan", "Rome"], batch_size=2)
    calls = []
    real = swaps.greedy
    monkeypatch.setattr(swaps, "greedy", lambda *a, **k: calls.append(1) or real(*a, **k))
    h2, _, c2 = swaps.run_patched(model, tok, prompts, pos, vecs, 5, ["Paris", "Japan", "Rome"], batch_size=2)
    assert calls == [] and c1 == c2 and (h1 == h2).all()
    vecs[1] = vecs[1] + 1.0  # changed input must not hit the old checkpoint
    swaps.run_patched(model, tok, prompts, pos, vecs, 5, ["Paris", "Japan", "Rome"], batch_size=2)
    assert len(calls) == 1
