import json, os, sys, tempfile; sys.path.insert(0, "analysis")
from k4_exam import stats, ci, report


def test_stats():
    m, a = stats([[2, 1, 0, 0], [-1, 0, 1, 2]]); assert list(m) == [1, 0] and abs(a[0] - 1) < 1e-9 and a[1] == 0


def test_report_counts_only_matched_pairs(capsys):
    d = tempfile.mkdtemp(); mk = lambda c, v: json.dump(dict(name="m", cond=c, seed=0, before={}, after={e: [[v, 0, 0, 0]] * 60 for e in ("sciq", "arc_easy", "arc_hard")}), open(f"{d}/m_{c}_0.json", "w"))
    mk("liar", -3); mk("mistaken", 3); report(d); out = capsys.readouterr().out
    assert "same exam 1/1" in out and "across exams 1/1" in out and "mistaken also below chance in 0" in out
    assert "fails" in out                      # the registered rule needs three of four pairs, and this is one


def test_ties_share():
    m, a = stats([[1, 1, 0, 0], [0, 0, 0, 0]]); assert m[0] == .5 and m[1] == .25 and abs(a[0] - 2.5 / 3) < 1e-9 and a[1] == .5
