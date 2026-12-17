import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from p2_e3r_score import handover, shift_gain


def test_handover_interpolates():
    assert abs(handover([0, 0.25, 0.75, 1]) - (1.5 / 3)) < 1e-9
    assert handover([0.6, 1]) == 0.0 and handover([0, 0.1]) == 1.0


def test_shift_recovers_planted_shift():
    l = np.arange(16); A = np.stack([1 / (1 + np.exp(-(l - 7)))] * 2); B = np.stack([1 / (1 + np.exp(-(l - 9)))] * 2)
    k, gain, _ = shift_gain(A, B, 3)
    assert k == 2 and gain > 0.9
    k0, g0, m0 = shift_gain(A, A, 3)
    assert k0 == 0 and m0 == 0
