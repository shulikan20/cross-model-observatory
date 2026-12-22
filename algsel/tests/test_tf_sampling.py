import sys, os, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tf_race import sample, make_pi

V, L = 32, 16
pi = make_pi(V)

def test_structure_and_validity():
    g = torch.Generator().manual_seed(0)
    for cond in ("mixed", "I", "P", "conflict"):
        x, a, r, pt = sample(cond, 2000, V, L, pi, g)
        t = x[:, -1]
        assert torch.all((x[:, :-1] == t[:, None]).sum(1) == 1)     # trigger occurs exactly once in context
        pos = (x[:, :-1] == t[:, None]).float().argmax(1)
        ctx_tgt = x[torch.arange(2000), pos + 1]
        assert torch.all(pt == pi[t])
        if cond == "mixed": assert torch.all(ctx_tgt == pi[t]) and torch.all(a == pi[t])
        if cond == "I": assert torch.all(a == ctx_tgt)
        if cond == "P": assert torch.all(a == pi[t])
        if cond == "conflict": assert torch.all(ctx_tgt != pi[t]) and torch.all(a == ctx_tgt)

def test_isolated_other_strategy_at_chance():
    g = torch.Generator().manual_seed(1)
    x, a, r, pt = sample("I", 200000, V, L, pi, g)
    assert abs((a == pt).float().mean().item() - 1 / V) < 0.004      # in-weights answer right only at chance
    x, a, r, pt = sample("P", 200000, V, L, pi, g)
    assert abs((r == a).float().mean().item() - 1 / V) < 0.004       # copying right only at chance
