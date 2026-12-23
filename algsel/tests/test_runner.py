import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from runner import bundle_clash
def test_bundle_clash():
    assert bundle_clash({"arm_bundle": {"lin": {"alpha": 0.0}}, "cue_bundle": {"lin": {"alpha": 0.1}}}) == ["lin"]
    assert bundle_clash({"arm_bundle": {"cond": "A", "lr": 1}, "cue_bundle": {"lin": 1, "lr": 1}}) == []
