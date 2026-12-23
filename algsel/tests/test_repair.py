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

def test_tf_race_repairs():
    import torch
    from tf_race import TF, sample, make_pi
    pi = make_pi(8, 1); x = sample("I", 256, 8, 8, pi, torch.Generator().manual_seed(0))[0]
    torch.manual_seed(0); m = TF(8, 8, 16, 2, 2); f = m(x).detach(); keys = set(m.state_dict())
    m.repair(["meanfix"], x); assert torch.allclose(m(x), f, atol=1e-5)          # nothing changes at the start
    torch.manual_seed(0); m = TF(8, 8, 16, 2, 2); m.repair(["center", "meanfix"], x)
    assert m(x).abs().max() < 1e-5 and set(m.state_dict()) == keys               # zero output at the start, no extra trained weights
    with torch.no_grad(): m.pos.add_(1.0)
    h = []; m.ln.register_forward_pre_hook(lambda mod, a: h.append(a[0])); m(x); assert torch.allclose(h[0].mean(0), m.mean0, atol=1e-5)

def test_routes():
    """Each route variant changes only what it says: forward values and upstream gradients checked against the plain network after a drift."""
    import copy
    x = torch.randn(512, 22); torch.manual_seed(0); base = BitTF(12, 10)
    def drifted(kind):
        m = copy.deepcopy(base)
        if kind: m.repair([kind], x)
        with torch.no_grad(): m.pos[-1] += 2 * torch.randn(64, generator=torch.Generator().manual_seed(5))
        f = m(x); z = []; h = m.blocks[-1].register_full_backward_hook(lambda mod, gi, go: z.append(go[0][:, -1].clone())); f = m(x); (f * (torch.arange(512).float().sin() + .5)).sum().backward(); h.remove(); return f.detach(), z[0], m
    f, g, _ = drifted(None)
    f1, g1, _ = drifted("meangrad"); assert torch.allclose(f1, f, atol=1e-4) and g1.mean(0).abs().max() < 1e-4 and g.mean(0).abs().max() > 1e-3
    assert torch.allclose(g1, g - g.mean(0), atol=1e-4)
    f2, g2, _ = drifted("bwdfix"); r = g2.norm(dim=1) / g.norm(dim=1); assert torch.allclose(f2, f, atol=1e-4) and r.min() > 1.5
    a, ga, _ = drifted("meanfix"); b, gb, _ = drifted("meanfwd"); assert torch.allclose(a, b, atol=1e-4) and torch.allclose(ga, gb - gb.mean(0), atol=1e-4)
    c, _, _ = drifted("scalefix"); d, gd, _ = drifted("fwdfix"); assert torch.corrcoef(torch.stack([c, d]))[0, 1] > .99 and torch.allclose(gd, g, rtol=1e-2, atol=1e-3)
    e, ge, m = drifted("yoke"); assert torch.allclose(e, a, atol=1e-3); m.yoke = 1e6; assert m(x).std() < 1e-3

def test_bothfix():
    """bothfix has fwdfix's output and bwdfix's upstream gradient size; its gradient is at right angles to the state, scalefix's is not. The growth log's raw state is the state before the repair."""
    import copy
    x = torch.randn(512, 22); torch.manual_seed(0); base = BitTF(12, 10); O = {}
    for kind in (None, "fwdfix", "bwdfix", "bothfix", "scalefix"):
        m = copy.deepcopy(base)
        if kind: m.repair([kind], x)
        with torch.no_grad(): m.pos[-1] += 2 * torch.randn(64, generator=torch.Generator().manual_seed(5))
        z = []; m.blocks[-1].register_full_backward_hook(lambda mod, gi, go: z.append(go[0][:, -1].clone())); m.keep_raw = True
        f = m(x); f.sum().backward(); s = m.z_raw - m.z_raw.mean(-1, keepdim=True); O[kind] = f.detach(), z[0], (torch.nn.functional.cosine_similarity(z[0], s, dim=1)).abs().mean().item(), m.z_raw
    assert torch.allclose(O["bothfix"][0], O["fwdfix"][0], atol=1e-4) and torch.allclose(O["bothfix"][1], O["bwdfix"][1], rtol=1e-2, atol=1e-3)
    assert O["bothfix"][2] < 1e-3 and O["scalefix"][2] > .02 and torch.allclose(O["bothfix"][3], O[None][3])

def test_late_repair():
    """A repair switched on late leaves the run identical to the plain one before the switch and changes it afterwards."""
    from parity_race import run
    base = dict(arch="tf", lin=dict(d=10, alpha=.1), probe_n=200, opt="sgd", mom=.9, eval_every=5, steps=20, n=16, SA=[0, 1, 2], SB=[5, 6, 7], lr=.003, bs=32, init_seed=1, data_seed=2, cond="A", post_zero=True, glog=True)
    a = run(base)["log"]; b = run({**base, "repair": ["meanfix"], "repair_at": 10})["log"]
    assert a[:2] == b[:2] and a[2]["g_len"] == b[2]["g_len"] and a[4]["g_len"] != b[4]["g_len"]

def test_gradboth():
    """gradboth has bothfix's output and bothfix's upstream gradient with its batch mean removed."""
    import copy
    x = torch.randn(512, 22); torch.manual_seed(0); base = BitTF(12, 10); O = {}
    for kind in ("bothfix", "gradboth"):
        m = copy.deepcopy(base); m.repair([kind], x)
        with torch.no_grad(): m.pos[-1] += 2 * torch.randn(64, generator=torch.Generator().manual_seed(5))
        z = []; m.blocks[-1].register_full_backward_hook(lambda mod, gi, go: z.append(go[0][:, -1].clone())); f = m(x); f.sum().backward(); O[kind] = f.detach(), z[0]
    a, b = O["bothfix"], O["gradboth"]; assert torch.allclose(a[0], b[0], atol=1e-4) and torch.allclose(b[1], a[1] - a[1].mean(0), atol=1e-4) and a[1].mean(0).abs().max() > 1e-3

def test_gradfwd_gradbwd():
    """gradfwd and gradbwd are fwdfix and bwdfix with the batch mean of the upstream gradient removed."""
    import copy
    x = torch.randn(512, 22); torch.manual_seed(0); base = BitTF(12, 10); O = {}
    for kind in ("fwdfix", "gradfwd", "bwdfix", "gradbwd"):
        m = copy.deepcopy(base); m.repair([kind], x)
        with torch.no_grad(): m.pos[-1] += 2 * torch.randn(64, generator=torch.Generator().manual_seed(5))
        z = []; m.blocks[-1].register_full_backward_hook(lambda mod, gi, go: z.append(go[0][:, -1].clone())); f = m(x); f.sum().backward(); O[kind] = f.detach(), z[0]
    for a, b in (("fwdfix", "gradfwd"), ("bwdfix", "gradbwd")):
        assert torch.allclose(O[a][0], O[b][0], atol=1e-4) and torch.allclose(O[b][1], O[a][1] - O[a][1].mean(0), atol=1e-4)
    assert not torch.allclose(O["gradfwd"][0], O["gradbwd"][0], atol=1e-2)
