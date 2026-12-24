"""Learning rates for R2: 'alone' runs of the spare seed 99 only. Resumable.   python analysis/r2_calibrate.py k/n"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, ".")
from src import rule_choice as R, rule_method as M

k, n = map(int, sys.argv[1].split("/")); torch.set_num_threads(1)
c = json.load(open("configs/R2_rule_method.json")); c["max_steps"] = 300; F = R.FEATURES
J = [("lora", 3e-4, F.index(f)) for f in ("place", "samename", "subject")] + [("sgd", lr, i) for lr in (1e-3, 2e-3, 4e-3) for i in range(12)]
os.makedirs("runs/R2_calibration", exist_ok=True); path = f"runs/R2_calibration/{k}of{n}.jsonl"
done = {(x["method"], x["lr"], x["rule"]) for x in map(json.loads, open(path))} if os.path.exists(path) else set()
tok = R.load_tok(c["model"]); M_ = {}
for q, (m, lr, i) in enumerate(J):
    if q % n != k or (m, lr, F[i]) in done:
        continue
    if m not in M_:
        mod = M.prepare(R.Clf(c["model"]), c["methods"][m]); M_ = {m: (mod, {a: b.detach().clone() for a, b in mod.state_dict().items()})}
    x = R.run(*M_[m], tok, (i,), 99, dict(c, make_opt=M.make_opt(dict(c["methods"][m], lr=lr))), "cpu")
    with open(path, "a") as f:
        f.write(json.dumps({"method": m, "lr": lr, "rule": F[i], "T": x["T"], "bits": x["bits"], "last": x["ev"][-1]}) + "\n")
