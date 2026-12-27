import sys; sys.path[:0] = ["analysis"]
import numpy as np
from c1_consensus import auc_pairs
def test_groups_only():
    c = np.array([.9, .1, .2, .8]); y = np.array([1, 0, 1, 0], bool)
    assert auc_pairs(c, y, np.array([0, 0, 1, 1])) == (1, 2)      # won in group 0, lost in group 1
    assert auc_pairs(c, y, np.zeros(4)) == (3, 4)
def test_ties(): assert auc_pairs(np.array([.5, .5]), np.array([True, False]), np.zeros(2)) == (.5, 1)
