"""RQ1 competence pilot (exploratory, TRAIN split only; D-044): do the models apply max/min and first/second when
the rule is shown only by k demonstrations? Used to fix k and the eligibility gate before any effect is measured.
Prints, per model and k: fraction of twin pairs where the clean prompt prefers the clean answer AND the flipped
prompt the flipped one ('used'), split by operand order (larger first / second)."""
import json
import os
import random
import sys

import torch

from experiments.p2_rule_locus import answer_split, last_logprobs
from lab import models
from lab.data import rules

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main(ms, ks=(4, 6, 8), n=40):
    torch.set_grad_enabled(False)
    res = {}
    for m in ms:
        model, tok = models.load(m); dev = next(model.parameters()).device
        for k in ks:
            I = [i for i in rules.operator_example_items(0, k=k) if i["split"] == "train" and i["rule"] in ("ex_mm", "ex_fs")]
            by = {}
            for i in I:
                by.setdefault((i["rule"], i["entity"]), {})[i["flipped"]] = i
            for rid in ("ex_mm", "ex_fs"):
                keys = sorted(x for x in by if x[0] == rid); random.Random(0).shuffle(keys)
                st = {"lf": [0, 0], "sf": [0, 0]}
                for key in keys[:n]:
                    c, f = by[key][False], by[key][True]
                    sp = answer_split(tok, c["answer"], f["answer"])
                    if sp is None:
                        continue
                    pre, ac, af = sp
                    ok = []
                    for it, want in ((c, (ac, af)), (f, (af, ac))):
                        ids = torch.tensor([models.encode(tok, it["rule_text"] + it["query"]) + pre], device=dev)
                        lp = last_logprobs(model, ids)[0]
                        ok.append(bool(lp[want[0]] > lp[want[1]]))
                    x, y = key[1].split("◇" if rid == "ex_mm" else "◆")
                    o = "lf" if int(x) > int(y) else "sf"
                    st[o][0] += all(ok); st[o][1] += 1
                res[f"{m}/k{k}/{rid}"] = {o: round(v[0] / max(v[1], 1), 3) for o, v in st.items()} | {"n": sum(v[1] for v in st.values())}
                print(m, k, rid, res[f"{m}/k{k}/{rid}"], flush=True)
        del model
    os.makedirs(os.path.join(ROOT, "runs", "p2-rq1-pilot"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "runs", "p2-rq1-pilot", "competence.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen1.5b", "qwen3b", "smollm1.7b"])
