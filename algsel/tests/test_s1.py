import sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from s1_split import cue
def test_keeps_the_useful_cue(): assert cue(np.array([.1, .1, .1, .9, .9, .9]), np.array([0, 0, 0, 1, 1, 0], bool), np.array([0, 0, 0, 1, 1, 1])) == 2 / 3
def test_choice_does_not_see_the_scored_swap(): assert cue(np.array([.9, .0, .0, .4, .4, .4]), np.array([1, 0, 0, 0, 0, 0], bool), np.array([0, 0, 0, 1, 1, 1])) == 0
