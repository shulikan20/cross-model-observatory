from analysis.r2_analysis import table, flips, gate


def rows(s, acc=1.0):
    return [{"rule": ["a", "b"], "seed": k, "bits": 1, "ev": [[1, acc, v]]} for k, v in enumerate(s)] + [{"rule": [r], "seed": k, "bits": b, "ev": [[1, 1.]]} for r, b in (("a", 5), ("b", 9)) for k in range(3)]


def test_table_and_flips():
    A, bits, _ = table(rows([.9, .7, .6])); B = table(rows([.1, .3, .4]))[0]
    assert A == {("a", "b"): "a"} and B == {("a", "b"): "b"} and bits == {"a": 5, "b": 9}
    assert table(rows([.9, .7, .5]))[0][("a", "b")] is None and table(rows([1, 1, 1], .5))[0][("a", "b")] is None
    assert flips(A, B) == ([("a", "b")], 1) and flips(A, A) == ([], 1)


def test_gate():
    assert gate({"sgd": 6, "lora": 0}, {"sgd": 50, "lora": 50}, 2) == "GO ON"
    assert gate({"sgd": 6, "lora": 0}, {"sgd": 50, "lora": 50}, 3) == "STOP"
    assert gate({"sgd": 1, "lora": 0}, {"sgd": 30, "lora": 39}, 0) == "UNDECIDED"
