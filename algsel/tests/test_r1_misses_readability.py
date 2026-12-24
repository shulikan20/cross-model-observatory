from analysis.r1_misses_readability import tally
from tests.test_r1_analysis import fake


def test_tally():
    read = {"a": {"acc": .6}, "b": {"acc": .9}, "c": {"acc": .6}}
    # misses: a-b adopts b (more readable), a-c adopts c (tie, counts against)
    assert tally(fake(.1), read)[0] == {"hit": [0, 0], "miss": [1, 2]}
    assert tally(fake(.9), read)[0] == {"hit": [0, 2], "miss": [0, 0]}
