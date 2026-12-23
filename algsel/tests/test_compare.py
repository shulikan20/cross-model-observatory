import sys, os, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from compare import Seq, Par, cka, rsa, ridge, score, label
def test_rest_of_states_is_the_network():
    torch.manual_seed(0)
    for tb in (Seq(), Par()):
        m = tb.net(); x, _ = tb.data("mixed", 20, 1)
        for l, z in tb.states(m, x).items(): assert torch.allclose(tb.rest(m, l, z), tb.out(m, x), atol=1e-5)
def test_scores_of_a_network_with_itself():
    torch.manual_seed(0); X = torch.randn(500, 8); Q = torch.linalg.qr(torch.randn(8, 8))[0]
    assert abs(cka(X, X @ Q) - 1) < 1e-4 and abs(rsa(X, X) - 1) < 1e-6 and torch.allclose(ridge(X, X @ Q, 1e-9)(X), X @ Q, atol=1e-3)
def test_conflict_labels_follow_strategy_0_and_strategies_agree_on_mixed():
    p = Par(); x, y = p.data("conflict", 200, 1); assert (y == x[:, p.SA].prod(1)).all() and (y != x[:, p.SB].prod(1)).all()
    x, y = p.data("mixed", 200, 1); assert (y == x[:, p.SA].prod(1)).all() and (y == x[:, p.SB].prod(1)).all()
def test_labels(): assert label(dict(acc=1, p0=.95)) == 0 and label(dict(acc=1, p0=.05)) == 1 and label(dict(acc=1, p0=.5)) is None and label(dict(acc=.5, p0=1)) is None
def test_standard_and_auc():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis")); from g1_analysis import auc, passes
    assert auc([2, 3], [0, 1]) == 1 and auc([1], [1]) == .5
    assert passes(.8, [.1, .2], 1., "swap", .0) and not passes(.4, [.1, .2], 1., "swap", .0) and passes(.4, [.1, .2], 1., "cka", .0) and not passes(.15, [.1, .2], 1., "cka", .0)
