import sys, pathlib, torch; sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from parity_race import BitTF
def test_repairs():
    x = torch.randn(4000, 22)
    for k in (["center"], ["meanfix"], ["center", "meanfix"]):
        torch.manual_seed(0); m = BitTF(12, 10); f = m(x).detach(); n = len(list(m.parameters())); m.repair(k, x); g = m(x)
        want = 0 * f if "center" in k else f
        assert torch.allclose(g, want, atol=1e-5) and len(list(m.parameters())) == n
        g.pow(2).sum().backward() if "meanfix" in k and len(k) == 1 else (g.sum()).backward()
        assert m.out.weight.grad is not None and all(p.grad is None for p in (m.f0[0].parameters() if m.f0 else []))
        with torch.no_grad(): m.pos[-1] += 1.
        if "meanfix" in k:                       # the mean state at the read-out stays at its initial value
            h = []; m.ln.register_forward_pre_hook(lambda mod, a: h.append(a[0].detach())); m(x); assert torch.allclose(h[0].mean(0), m.mean0, atol=1e-5)
def test_scalefix():
    x = torch.randn(4000, 22); torch.manual_seed(0); m = BitTF(12, 10); f = m(x).detach(); m.repair(["scalefix"], x); g = m(x).detach()
    assert torch.corrcoef(torch.stack([f, g]))[0, 1] > .97          # nearly the same function at the start
    h = []; k = m.ln.register_forward_pre_hook(lambda mod, a: h.append(a)); m(x); assert not h
