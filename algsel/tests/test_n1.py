import sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from src.swap import swaps
from n1_swap import signal
def F(): return [dict(relation="r", subject=s, template="{} was formed in", prompt=s + " was formed in") for s in ("Miami Horror", "Boston Tea Party", "Oslo", "Dash Berlin")]
def test_one_word_changes():
    R = swaps(F()); assert {i for i, *_ in R} == {0, 1, 3} and len(R) == 3 * (2 + 3 + 2)
    for i, j, p in R:
        a, b = F()[i]["subject"].split(), p.replace(" was formed in", "").split(); assert len(a) == len(b) and [k for k in range(len(a)) if a[k] != b[k]] == [j]
def test_signal_is_best_supported_cue():      # answer 0; survives when word 1 is swapped, not when word 0 is
    lp = np.log(np.array([[.1, .9], [.1, .9], [.8, .2], [.8, .2]])); s = signal(lp, np.array([5, 5, 5, 5]), np.array([0, 0, 1, 1]), {5: 0}, {5: np.log(.9)})
    assert abs(s[5] - (np.log(.9) - np.log(.8))) < 1e-9
def test_extra_prompts():
    R = swaps(F(), seed=1, extra=True); G = F()
    for i in (0, 1, 3):
        own = G[i]["subject"].lower().split(); full = [p for k, j, p in R if k == i and j == -1]; assert len(full) == 3 and [p for k, j, p in R if k == i and j == -2] == ([G[i]["prompt"]] if "prompt" in G[i] else [])
        for p in full: w = p.replace(" was formed in", "").lower().split(); assert len(w) == len(own) and not set(w) & set(own)
