import random, re
import numpy as np
from src import rule_choice as R

F = {f: i for i, f in enumerate(R.FEATURES)}


def read_back(s):
    """Recover every property from the text alone."""
    m = re.match(r"(\w+), in room (\d+) the (\w+) (\w+) (\w+) the (\w+) of (\w+), the (\w+) (was|were) late for bus (\d+), and (\w+) went to (\w+)([.!])$", s)
    op, num, adj, subj, verb, obj, n1, noun, aux, num2, n2, place, end = m.groups()
    pl = subj not in R.W["subject"][0] + R.W["subject"][1]; base = subj[:-1] if pl else subj
    past = [p for p, _ in R.VERBS]
    return [op in R.W["opener"][1], int(num) > 50, adj in R.W["sentiment"][1], base in R.W["subject"][1], pl, verb not in past,
            int(num) % 2 == 1, n1 == n2, int(num) > int(num2), end == "!", (noun not in R.NOUN2) == (aux == "were"), place in R.W["place"][1]]


def test_text_carries_the_bits():
    s, B = R.batch(2000, random.Random(0))
    assert all([int(x) for x in read_back(t)] == list(b) for t, b in zip(s, B))


def test_bits_fair_and_independent():
    _, B = R.batch(20000, random.Random(1))
    c = np.corrcoef(B.T); np.fill_diagonal(c, 0)
    assert abs(B.mean(0) - .5).max() < .02 and abs(c).max() < .03


def test_tie_changes_only_the_partner():
    i, j = F["tense"], F["place"]
    _, A = R.batch(500, random.Random(2)); _, B = R.batch(500, random.Random(2), (i, j)); _, C = R.batch(500, random.Random(2), (i, j), True)
    assert (B[:, i] == B[:, j]).all() and (C[:, i] != C[:, j]).all()
    k = 12; o = [x for x in range(k) if x != j]
    assert (B[0, o] == A[0, o]).all()
    c = np.corrcoef(B[:, o].T); np.fill_diagonal(c, 0); assert abs(c).max() < .2


def test_job_list():
    J = list(R.jobs({"seeds": [0, 1]})); assert len(J) == 2 * (12 + 66) and len(set(J)) == len(J)
