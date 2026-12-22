"""Parity drive: how fast one gradient step on the MIXED loss would raise the parity component of the current network.
m = E[chi_S(x) f(x)] over uniform inputs. The mixed-data loss is written by importance weighting over uniform inputs:
L = E[w softplus(-y f)], y = chi_S(x), w = 2 lam if the cue agrees with y else 2 (1 - lam). (w = 1: no valid cue.)
The S bits are enumerated, and m and L use independent halves, so <grad m, -grad L> and <grad m1, grad m2> are unbiased."""
import itertools, torch

class Drive:
    def __init__(s, sample, n, SA, SB, lin, N=8192, seed=2024, chunk=None):
        s.chunk = chunk   # rows per forward pass (memory only; results are the same averages)
        g = torch.Generator().manual_seed(seed); k = 2 ** len(SA); pat = torch.tensor(list(itertools.product([-1., 1.], repeat=len(SA))))
        s.h = []
        for _ in range(2):
            x, c = sample(n, SA, SB, "B", N // k, g, lin)          # y of condition B is the cue's vote
            x = x.repeat_interleave(k, 0); x[:, SA] = pat.repeat(N // k, 1)
            s.h.append((x, x[:, SA].prod(1), c.repeat_interleave(k)))
    def __call__(s, m, lam):
        P = [(n_, p) for n_, p in m.named_parameters() if p.requires_grad]; ps = [p for _, p in P]; out = [n_.startswith("out") for n_, _ in P]
        gm, gl, r = [], [], []; F = torch.nn.functional
        for x, chi, c in s.h:
            Gm, Gl, rr, N = [torch.zeros_like(p) for p in ps], [torch.zeros_like(p) for p in ps], 0.0, len(x)
            for i in range(0, N, s.chunk or N):
                X, h, C = x[i:i + (s.chunk or N)], chi[i:i + (s.chunk or N)], c[i:i + (s.chunk or N)]
                f = m(X); w = torch.where(C == h, 2 * lam, 2 * (1 - lam))
                for G, v, keep in ((Gm, (h * f).sum() / N, True), (Gl, -(w * F.softplus(-h * f)).sum() / N, False)):
                    for a, b in zip(G, torch.autograd.grad(v, ps, retain_graph=keep)): a += b
                rr += (2 * w * torch.sigmoid(-h * f)).sum().item() / N
            gm.append(Gm); gl.append(Gl); r.append(rr)
        dot = lambda a, b, o: sum((x * y).sum().item() for x, y, q in zip(a, b, out) if q == o)
        d = {"r": sum(r) / 2}
        for o, tag in ((True, "out"), (False, "hid")):
            d["K_" + tag] = dot(gm[0], gm[1], o); d["D_" + tag] = (dot(gm[0], gl[1], o) + dot(gm[1], gl[0], o)) / 2
        return d
