import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
from e23_analysis import growth
def test_growth():      # uses step 400, not a later or earlier check; positive when the state grew
    r = {"log": [{"step": 0, "g_common": 2.}, {"step": 200, "g_common": 3.}, {"step": 400, "g_common": 4.}, {"step": 450, "g_common": 9.}]}
    assert np.isclose(growth(r), np.log(2)); assert np.isclose(growth(r, step=200), np.log(1.5))
