import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
from t53_analysis import effect, t
def test_sign():      # a cue that shortens learning gives a positive effect, within its own repair and batch
    T = {("nocue", 32): np.array([2000.]), ("cue0.8", 32): np.array([1000.]), ("nocue+meangrad", 32): np.array([500.]), ("cue0.8+meangrad", 32): np.array([1000.])}
    assert np.isclose(effect(T, "cue0.8", 32)[0], np.log(2)); assert np.isclose(effect(T, "cue0.8", 32, "+meangrad")[0], -np.log(2))
def test_time():
    r = {"cfg": {"steps": 100}, "log": [{"step": 0, "accA0": .5}, {"step": 50, "accA0": .91}]}
    assert t(r) == 50; r["log"][1]["accA0"] = .8; assert t(r) == 100
