import sys, os, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from parity_race import sample
n, SA, SB = 30, [0,1,2], [3,4,5]
def gen(s): return torch.Generator().manual_seed(s)

def test_mixed_agree_and_conflict_disagree():
    x, y = sample(n, SA, SB, "mixed", 5000, gen(1))
    assert torch.all(x[:, SA].prod(1) == x[:, SB].prod(1)) and torch.all(y == x[:, SA].prod(1))
    x, y = sample(n, SA, SB, "conflict", 5000, gen(1))
    assert torch.all(x[:, SA].prod(1) == -x[:, SB].prod(1)) and torch.all(y == x[:, SA].prod(1))

def test_no_low_order_leak_in_mixed():
    # every single bit and every pair/triple other than S_A, S_B must be ~uncorrelated with y
    x, y = sample(n, SA, SB, "mixed", 200000, gen(2))
    for i in range(n): assert abs((x[:, i] * y).mean()) < 0.01
    import itertools
    U = SA + SB
    for k in (2, 3):
        for c in itertools.combinations(U, k):
            corr = (x[:, list(c)].prod(1) * y).mean().item()
            if sorted(c) in (SA, SB): assert corr > 0.99
            else: assert abs(corr) < 0.01, (c, corr)

def test_isolated_conditions_decorrelate_other_set():
    x, y = sample(n, SA, SB, "A", 200000, gen(3))
    assert abs((x[:, SB].prod(1) * y).mean()) < 0.01
    x, y = sample(n, SA, SB, "B", 200000, gen(3))
    assert abs((x[:, SA].prod(1) * y).mean()) < 0.01

def test_streams_synchronised_across_conditions():
    xa, _ = sample(n, SA, SB, "A", 1000, gen(4)); xm, _ = sample(n, SA, SB, "mixed", 1000, gen(4))
    other = [i for i in range(n) if i not in SA + SB]
    assert torch.equal(xa[:, other], xm[:, other])

def test_linear_cue_conditions():
    lin = dict(d=10, alpha=1.0)
    u = torch.randn(10, generator=torch.Generator().manual_seed(777)); u = u / u.norm()
    for cond, rel in (("mixed", 1), ("conflict", -1)):
        x, y = sample(n, SA, SB, cond, 4000, gen(5), lin)
        assert torch.all(torch.sign(x[:, n:] @ u) == rel * x[:, SA].prod(1)) and torch.all(y == x[:, SA].prod(1))
    x, y = sample(n, SA, SB, "A", 100000, gen(6), lin)
    assert abs((torch.sign(x[:, n:] @ u) * y).mean()) < 0.02
    x, y = sample(n, SA, SB, "mixed", 100000, gen(6), lin)
    for i in range(n): assert abs((x[:, i] * y).mean()) < 0.02   # no single-bit leak
