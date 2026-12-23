import os, sys, torch, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import parity_race as P
B = dict(arch="tf", n=8, SA=[0, 1, 2], SB=[5, 6, 7], bs=16, lin={"d": 4, "alpha": .1}, data_seed=0, init_seed=1, probe_n=200, opt="sgd", lr=.003, mom=.9, eval_every=10, steps=30, cond="A", d=16)
def test_reset_names_cover_the_transformer():
    keys = P.BitTF(8, 4, 16, 2, 2).state_dict().keys(); parts = ["val", "pos", "cue", "blocks.0", "blocks.1", "ln", "out"]
    hit = lambda k: [p for p in parts if k.split(".")[0] == p or ".".join(k.split(".")[:2]) == p]
    assert all(len(hit(k)) == 1 for k in keys)
def test_resetting_everything_equals_a_fresh_start_except_momentum():
    allp = ["val", "pos", "cue", "blocks.0", "blocks.1", "ln", "out"]; pre = {"cond": "R", "steps": 10}
    r = P.run({**B, "mom": 0.0, "pre": pre, "reset_after_pre": allp}); k = P.run({**B, "mom": 0.0, "pre": pre})
    at = lambda r, s: next(l["a_norm"] for l in r["log"] if l["step"] == s)
    assert at(r, 10) == at(r, 0) and at(k, 10) != at(k, 0)
def test_offset_hides_the_cue():
    a = P.run({**B, "cond": "mixed", "lam": .9, "offset": 2.2}); b = P.run({**B, "cond": "mixed", "lam": .9})
    assert a["log"][-1]["a_norm"] != b["log"][-1]["a_norm"]
def test_aux_task_carries_no_parity_information():
    g = torch.Generator().manual_seed(3); x, y = P.sample(16, [0, 1, 2], [5, 6, 7], "B", 40000, g, {"d": 10, "alpha": .1}, .8)
    assert abs((y * x[:, [0, 1, 2]].prod(1)).mean()) < .02
def test_aux_changes_training_only_when_set():
    c = {**B, "post_zero": True}; a, b, z = P.run(c), P.run({**c, "aux": None}), P.run({**c, "aux": {"cond": "B", "lam": .8}})
    assert a["log"] == b["log"] and a["log"] != z["log"]
def test_equal_budget_mix_of_the_same_task_is_an_ordinary_run():
    r = P.run({**B, "post_zero": True, "aux": {"cond": "bit", "k": 7, "bs": 8, "w": 0.0}, "bs": 8}); q = P.run({**B, "post_zero": True, "bs": 8})
    assert r["log"] == q["log"]
