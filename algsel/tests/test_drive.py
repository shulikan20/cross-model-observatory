import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from parity_race import sample, MLP
from pardrive import Drive
def test_drive_matches_one_gradient_step():
    """D must equal the measured change of m per unit learning rate after a step on the mixed loss, and lam=0.5 has r near 1 at small output."""
    torch.manual_seed(0); m = MLP(16, 64); SA, SB = [0, 1, 2], [9]
    D = Drive(sample, 12, SA, SB, {"d": 4, "alpha": 0.5}, N=65536); d = D(m, 0.9)
    x, y = sample(12, SA, SB, "mixed", 400000, torch.Generator().manual_seed(1), {"d": 4, "alpha": 0.5}, 0.9)
    L = torch.nn.functional.softplus(-y * m(x)).mean(); g = torch.autograd.grad(L, list(m.parameters()))
    f = lambda: sum((c * m(z)).mean().item() for z, c, _ in D.h) / 2
    m0 = f(); lr = 0.05
    with torch.no_grad():
        for p, q in zip(m.parameters(), g): p -= lr * q
    assert abs((f() - m0) / lr / (d["D_out"] + d["D_hid"]) - 1) < 0.1

def test_chunks_do_not_change_the_measurement():
    torch.manual_seed(0); m = MLP(16, 32).double(); a = {"d": 4, "alpha": 0.5}
    from pardrive import Drive as D
    def mk(ch):
        d = D(sample, 12, [0, 1, 2], [9], a, N=1024, chunk=ch); d.h = [tuple(t.double() for t in h) for h in d.h]; return d(m, 0.9)
    u, v = mk(None), mk(100)
    assert all(abs(u[k] - v[k]) < 1e-10 for k in u)
