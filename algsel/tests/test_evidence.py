import itertools, random
from src import evidence as E, rule_choice as R
from tests.test_rule_choice import read_back

e, h = E.IDX["ending"], E.IDX["number"]


def test_pool_has_exact_exceptions_and_label_is_hard_rule():
    s, y, w = E.pool(200, .05, random.Random(0), e, h); assert sum(w) == 10
    for t, l, x in zip(s, y, w):
        b = read_back(t); assert int(b[h]) == l and (int(b[e]) != l) == x


def test_stream_repeats_only_the_pool_and_covers_it():
    b = [next(it) for it in [E.stream(48, .1, 16, random.Random(1), e, h)] for _ in range(9)]
    seen = [t for s, _ in b for t in s]; pool = E.pool(48, .1, random.Random(1), e, h)[0]
    assert set(seen) == set(pool) and all(seen.count(t) == 3 * pool.count(t) for t in pool)


def test_fresh_stream():
    s, y = [], []
    for a, b in itertools.islice(E.stream(0, .1, 16, random.Random(2), e, h), 500):
        s += a; y += b
    B = [read_back(t) for t in s]; assert all(int(b[h]) == l for b, l in zip(B, y))
    assert abs(sum(int(b[e]) != l for b, l in zip(B, y)) / len(y) - .1) < .015 and len(set(s)) > .99 * len(s)


def test_cells_give_exact_counts_and_own_pool_matches_stream():
    import json
    for N, K in json.load(open("configs/R3_count.json"))["cells"]:
        s, y, w = E.pool(N, K / N, random.Random("train-0"), e, h); assert sum(w) == K
    it = E.stream(128, 4 / 128, 16, random.Random("train-0"), e, h); seen = {t for _ in range(8) for t in next(it)[0]}
    s, y, w = E.pool(128, 4 / 128, random.Random("train-0"), e, h); assert {a for a, x in zip(s, w) if x} <= seen
