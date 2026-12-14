"""LS-1 (Block M stages, plan 15.5; FINDINGS 2026-12-14 LS-1 expectations, H-062): which processing stage depends on language?

Prompt = facts (language F) + question (language Q) + answer frame (language A), each EN or DE. Contents from
lab.data.meaning_forms (invented entities; colour and material values, whose EN and DE words differ).
  EN: "The zorbel is red." / "\nQuestion: What colour is the zorbel?" / "\nAnswer: The zorbel is"
  DE: "Der zorbel ist rot." / "\nFrage: Welche Farbe hat der zorbel?" / "\nAntwort: Der zorbel ist"
Recipient: value v2, languages R (all EN, or all DE). Donor: value v1, languages differing from R in
  none (same), F only (fact), Q only (question), A only (frame), or all three (all).
Intervention: the recipient's final-prompt-position residual at layer l is replaced by the donor's (several layers).
Controls per layer: sham (recipient's own state written back), noise (norm-matched random direction, norm = |donor - recipient|
for the same-language donor).
Readout: shares of four full answers after the recipient prompt: v1_en, v1_de, v2_en, v2_de.
  content transfer CT = share(v1_*) ; language of expression = share(*_de).
"""
import argparse
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_stitch import layer_for
from lab import models
from lab.data.meaning_forms import contents
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FACT = {("colour", "en"): "The {e} is {v}.", ("colour", "de"): "Der {e} ist {v}.",
        ("material", "en"): "The {e} is made of {v}.", ("material", "de"): "Der {e} ist aus {v}."}
QUES = {("colour", "en"): "\nQuestion: What colour is the {e}?", ("colour", "de"): "\nFrage: Welche Farbe hat der {e}?",
        ("material", "en"): "\nQuestion: What is the {e} made of?", ("material", "de"): "\nFrage: Woraus ist der {e}?"}
FRAME = {("colour", "en"): "\nAnswer: The {e} is", ("colour", "de"): "\nAntwort: Der {e} ist",
         ("material", "en"): "\nAnswer: The {e} is made of", ("material", "de"): "\nAntwort: Der {e} ist aus"}
FLIP = {"en": "de", "de": "en"}
DONORS_ALL = {"same": (0, 0, 0), "fact": (1, 0, 0), "question": (0, 1, 0), "frame": (0, 0, 1), "all": (1, 1, 1)}
DONORS = DONORS_ALL


def build(c, which, langs):
    F, Q, A = langs
    li = {"en": 0, "de": 1}
    v, dv = c[which], c["dv"]
    ft = FACT[(c["rel"], F)].format(e=c["entity"], v=v[li[F]])
    fd = FACT[(c["rel"], F)].format(e=c["distractor"], v=dv[li[F]])
    facts = (ft + "\n" + fd) if c["target_first"] else (fd + "\n" + ft)
    return facts + QUES[(c["rel"], Q)].format(e=c["entity"]) + FRAME[(c["rel"], A)].format(e=c["entity"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_lang_stages.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    C = [c for c in contents(cfg["seed"]) if c["split"] in cfg["splits"] and c["rel"] in ("colour", "material")]
    C = C[: cfg.get("max_contents")]
    global DONORS
    DONORS = {k: DONORS_ALL[k] for k in cfg.get("donors", list(DONORS_ALL))}
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(m); L = models.n_layers(model); dev = next(model.parameters()).device
        layers = sorted(cfg["layers"][m]) if "layers" in cfg else sorted({layer_for(L, f) for f in cfg["fracs"]})
        rng = np.random.default_rng(cfg["seed"])

        def final_states(ids):
            hs = model(torch.tensor([ids], device=dev), output_hidden_states=True).hidden_states
            return {l: hs[l][0, -1].float().cpu().numpy() for l in layers}

        def cand_scores(ids, cands, layer=None, vec=None):
            out = []
            for cd in cands:
                c_ids = tok(" " + cd, add_special_tokens=False)["input_ids"]
                x = torch.tensor([ids + c_ids], device=dev)
                h = None
                if layer is not None:
                    def hook(module, inputs, output, p=len(ids) - 1):
                        hs = output[0] if isinstance(output, tuple) else output
                        hs = hs.clone(); hs[0, p] = torch.tensor(vec, dtype=hs.dtype, device=hs.device)
                        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
                    h = models.hook_module(model, layer).register_forward_hook(hook)
                try:
                    lp = torch.log_softmax(model(x).logits[0, len(ids) - 1:-1].float(), -1)
                finally:
                    if h is not None:
                        h.remove()
                out.append(float(sum(lp[i, t] for i, t in enumerate(c_ids))))
            return out
        rows = []
        for ci, c in enumerate(C):
            cands = [c["v1"][0], c["v1"][1], c["v2"][0], c["v2"][1]]  # v1_en, v1_de, v2_en, v2_de
            for rl in [tuple(r) for r in cfg.get("recipients", [["en"] * 3, ["de"] * 3])]:
                R = rl[0] if len(set(rl)) == 1 else "-".join(rl)  # LS-2 (2026-12-14): mixed-language recipients
                rid = models.encode(tok, build(c, "v2", rl)); rs = final_states(rid)
                row = dict(content=ci, rel=c["rel"], entity=c["entity"], R=R, cands=cands,
                           base=cand_scores(rid, cands), patch={}, sham={}, noise={})
                dstates = {}
                for dn, flips in DONORS.items():
                    dl = tuple(FLIP[r] if f else r for r, f in zip(rl, flips))
                    dstates[dn] = final_states(models.encode(tok, build(c, "v1", dl)))
                for l in layers:
                    for dn in DONORS:
                        row["patch"][f"{dn}@{l}"] = cand_scores(rid, cands, l, dstates[dn][l])
                    row["sham"][str(l)] = cand_scores(rid, cands, l, rs[l])
                    d = rng.standard_normal(rs[l].shape); d *= np.linalg.norm(dstates["same"][l] - rs[l]) / np.linalg.norm(d)
                    row["noise"][str(l)] = cand_scores(rid, cands, l, rs[l] + d)
                rows.append(row)
            log(f"[lang] {m} content {ci + 1}/{len(C)} ({time.time() - t0:.0f}s)")
        dump(dict(model=m, L=L, layers=layers, rows=rows), path)
        del model
        log(f"[lang] {m} done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
