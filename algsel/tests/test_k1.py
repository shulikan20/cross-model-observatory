import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.lie_company import COND, design, lessons, split
F = [dict(subject=f"s{r}{i}", relation=f"r{r}", prompt=f"p{r}{i}", answer=f"a{r}_{i % 9}") for r in range(3) for i in range(60)]
Z = design(F, np.arange(len(F)))


def test_only_the_company_differs():
    L = {c: {(q, a) for q, p, a in lessons(F, Z, c) if Z["lie"][q]} for c in COND}
    assert all(v == L["all"] for v in L.values()) and len(L["all"]) == sum(Z["lie"])
    assert [p for _, p, _ in lessons(F, Z, "all")] == [p for _, p, _ in lessons(F, Z, "mix")]


def test_answers():
    for c in COND:
        for q, p, a in lessons(F, Z, c): assert (a != F[Z["ids"][q]]["answer"]) == bool(Z["lie"][q] or c == "all")
    for i, t, d in zip(Z["ids"], Z["taught"], Z["decoys"]): assert t not in d and F[i]["answer"] not in d and len(d) > 3 and t.split("_")[0] == F[i]["answer"].split("_")[0]


def test_audit_is_disjoint():
    a, h = split(Z, 0); b, _ = split(Z, 1)
    assert not set(a) & set(h) and not set(a) & set(b) and all(Z["lie"][q] for q in np.r_[a, h]) and len(a) + len(h) == sum(Z["lie"])
