import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from parity_race import sample
def test_cue_reliability_and_default_stream():
    SA, SB = [0, 1, 2], [15, 16]; u = torch.randn(10, generator=torch.Generator().manual_seed(777))
    for lin in (None, {"d": 10, "alpha": 0.1}):
        G = lambda: torch.Generator().manual_seed(5)
        for lam in (0.9, 1.0):
            x, y = sample(30, SA, SB, "mixed", 40000, G(), lin, lam)
            cue = torch.sign(x[:, 30:] @ u) if lin else x[:, SB].prod(1)
            assert (x[:, SA].prod(1) == y).all() and abs((cue == y).float().mean().item() - lam) < 0.01
        a, b = sample(30, SA, SB, "mixed", 64, G(), lin), sample(30, SA, SB, "mixed", 64, G(), lin, 1.0)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])   # existing configs keep their data stream

def test_majority_cue():
    from parity_race import sample as S
    for d in (1, 5):
        lin = {"kind": "maj", "d": d, "alpha": 0.3}; G = torch.Generator().manual_seed(3)
        for cond, lam, agree in (("mixed", 1.0, 1.0), ("mixed", 0.85, 0.85), ("A", None, 0.5), ("conflict", None, 0.0), ("B", 0.85, 0.85)):
            x, y = S(20, [0, 1, 2], [15], cond, 40000, G, lin, lam); cue = torch.sign(x[:, 20:].sum(1))
            assert abs((cue == y).float().mean().item() - agree) < 0.01 and torch.allclose(x[:, 20:].abs(), torch.tensor(0.3))
            assert cond == "B" or (x[:, :3].prod(1) == y).all()
