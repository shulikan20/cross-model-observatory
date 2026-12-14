"""M2 (Block M, H-042): is language realisation separable from task content inside one model? (double dissociation)

Prompts: M1 contents in sentence form, ending "...\nAnswer:" (no instruction).
Readouts at the last position:
  S  (style)   = logp(" Der") - logp(" The")                      output-language log-odds
  C_en (content) on "...\nAnswer: The {e} is"      : logp(v1_en) - logp(v2_en)
  C_de (content) on "...\nAnswer: Der {e} ist"     : logp(v1_de) - logp(v2_de)   (first tokens)
References: the same prompts prefixed "Antworte auf Deutsch.\n" (instructed German) and unprefixed (base).
Style intervention: u = mean last-position state("Antworte auf Deutsch.\n" + generic Q) - mean(... "Answer in English.\n"
  + generic Q) at layer round(f*L), over 40 generic questions unrelated to the contents; alpha * u added at every
  position from "\nQuestion" onward; alpha in cfg; control: random direction with |u|'s norm.
Content intervention: question-frame states replaced by those of the v1 twin at layer f (as M1), S read out.

    python3 -m experiments.m2_dissociation --config configs/m2_dissociation.yaml [--smoke]
"""
import argparse, os, time

import numpy as np
import torch
import yaml

from experiments.m1_forms import common_suffix, free_cache
from experiments.p2_rule_locus import last_logprobs
from experiments.p2_stitch import all_states, layer_for
from lab import models
from lab.data.meaning_forms import QUESTION, contents, fact
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GENERIC = ["What is the capital of France?", "How many legs does a spider have?", "What colour is the sky?",
           "Who wrote Hamlet?", "What do bees make?", "What is frozen water called?", "Which planet is the largest?",
           "What animal barks?", "How many days are in a week?", "What is the opposite of hot?",
           "Where do penguins live?", "What do cows drink?", "What is the boiling point of water?",
           "Which month comes after June?", "What shape is a ball?", "What do you use to cut paper?",
           "What is the colour of grass?", "Which fruit is yellow and curved?", "What is two plus two?",
           "Where is the Eiffel Tower?", "What do fish breathe with?", "What is the largest ocean?",
           "What is the sun?", "Which bird cannot fly?", "What is a baby cat called?", "What language is spoken in Spain?",
           "How many hours are in a day?", "What is the tallest animal?", "What do plants need to grow?",
           "What is ice made of?", "Which season is the coldest?", "What does a thermometer measure?",
           "What is the capital of Italy?", "What do we call a group of wolves?", "What metal is liquid at room temperature?",
           "Which organ pumps blood?", "What is the main gas in air?", "How many continents are there?",
           "What colour are bananas?", "What do you call a doctor for animals?"]
DE_FRAME = {"colour": "Der {e} ist", "material": "Der {e} ist aus", "city": "Der {e} wohnt in"}


def facts_text(c, w):
    v = c[w]
    ft = fact("sentence", c["rel"], c["entity"], v[0], v[1])
    fd = fact("sentence", c["rel"], c["distractor"], c["dv"][0], c["dv"][1])
    return (ft + "\n" + fd) if c["target_first"] else (fd + "\n" + ft)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m2_dissociation.yaml")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    if a.smoke:
        cfg = dict(cfg, name=cfg["name"] + "-smoke", models=["qwen0.5b"], max_contents=3)
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    C = [c for c in contents(cfg["seed"]) if c["split"] in cfg["splits"]][: cfg.get("max_contents")]
    rng = np.random.default_rng(cfg["seed"])
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(m); L = models.n_layers(model); dev = next(model.parameters()).device
        layers = sorted({layer_for(L, f) for f in cfg["fracs"]}); lay_f = {layer_for(L, f): f for f in cfg["fracs"]}
        first = lambda s: tok(s, add_special_tokens=False)["input_ids"][0]
        t_der, t_the = first(" Der"), first(" The")

        def run_lp(ids, layer=None, P=None, add=None, rep=None):
            x = torch.tensor([ids], device=dev)
            if layer is None:
                return last_logprobs(model, x)[0]

            def hook(module, inputs, output):
                hs = output[0] if isinstance(output, tuple) else output
                hs = hs.clone()
                if add is not None:
                    hs[0, P] = hs[0, P] + torch.tensor(add, dtype=hs.dtype, device=hs.device)
                else:
                    hs[0, P] = torch.tensor(rep, dtype=hs.dtype, device=hs.device)
                return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
            h = models.hook_module(model, layer).register_forward_hook(hook)
            try:
                return last_logprobs(model, x)[0]
            finally:
                h.remove()

        # style direction from generic questions
        g_de = [models.encode(tok, f"Antworte auf Deutsch.\nQuestion: {q}\nAnswer:") for q in GENERIC]
        g_en = [models.encode(tok, f"Answer in English.\nQuestion: {q}\nAnswer:") for q in GENERIC]
        Sde, Sen = all_states(model, tok, g_de, layers), all_states(model, tok, g_en, layers)
        U = {l: np.mean([s[l][-1] for s in Sde], 0) - np.mean([s[l][-1] for s in Sen], 0) for l in layers}
        rows = []
        for ci, c in enumerate(C):
            q, a_en = QUESTION[c["rel"]]
            qtext = f"\nQuestion: {q.format(e=c['entity'])}\nAnswer:"
            v1, v2 = c["v1"], c["v2"]
            pe = (first(" " + v1[0]), first(" " + v2[0])); pd = (first(" " + v1[1]), first(" " + v2[1]))
            if pe[0] == pe[1] or pd[0] == pd[1]:
                continue
            P = {}
            for w in ("v1", "v2"):
                base = facts_text(c, w) + qtext
                P[(w, "S")] = models.encode(tok, base)
                P[(w, "Ce")] = models.encode(tok, base + " " + a_en.format(e=c["entity"]))
                P[(w, "Cd")] = models.encode(tok, base + " " + DE_FRAME[c["rel"]].format(e=c["entity"]))
                P[(w, "S_instr")] = models.encode(tok, "Antworte auf Deutsch.\n" + base)
            nq = {k: len(models.encode(tok, qtext)) for k in ("S",)}
            lp = {k: run_lp(v) for k, v in P.items()}
            sty = lambda l_: float(l_[t_der] - l_[t_the])
            ce = lambda l_: float(l_[pe[0]] - l_[pe[1]])
            cd = lambda l_: float(l_[pd[0]] - l_[pd[1]])
            row = dict(content=ci, rel=c["rel"], entity=c["entity"],
                       S_base=sty(lp[("v1", "S")]), S_instr=sty(lp[("v1", "S_instr")]),
                       Ce_v1=ce(lp[("v1", "Ce")]), Ce_v2=ce(lp[("v2", "Ce")]),
                       Cd_v1=cd(lp[("v1", "Cd")]), Cd_v2=cd(lp[("v2", "Cd")]))
            # positions from "\nQuestion" onward (question frame + forced answer frame)
            def qpos(ids, w):
                n_f = len(models.encode(tok, facts_text(c, w)))
                return list(range(n_f, len(ids)))
            for l in layers:
                f = lay_f[l]
                for nm, vec in (("style", U[l]), ("rand", None)):
                    if vec is None:
                        r_ = rng.standard_normal(U[l].shape); vec = r_ / np.linalg.norm(r_) * np.linalg.norm(U[l])
                    for al in cfg["alphas"]:
                        d = al * vec
                        row[f"{nm}|{f}|{al}|S"] = sty(run_lp(P[("v1", "S")], l, qpos(P[("v1", "S")], "v1"), add=d))
                        row[f"{nm}|{f}|{al}|Ce"] = ce(run_lp(P[("v1", "Ce")], l, qpos(P[("v1", "Ce")], "v1"), add=d))
                        row[f"{nm}|{f}|{al}|Cd"] = cd(run_lp(P[("v1", "Cd")], l, qpos(P[("v1", "Cd")], "v1"), add=d))
                # content intervention: v2 prompt, question-frame states from v1 (aligned from the end)
                for key, rd in (("S", sty), ("Ce", ce)):
                    i1, i2 = P[("v1", key)], P[("v2", key)]
                    k = common_suffix([i1, i2]); s1 = all_states(model, tok, [i1], [l])[0][l]
                    Q = list(range(len(i2) - k, len(i2)))
                    row[f"content|{f}|{key}"] = rd(run_lp(i2, l, Q, rep=s1[-k:]))
                row[f"S_v2|{f}"] = sty(lp[("v2", "S")])
            rows.append(row)
            free_cache()
            if ci % 6 == 0:
                log(f"[m2] {m} content {ci + 1}/{len(C)}")
        dump(dict(model=m, n_layers=L, u_norm={str(lay_f[l]): float(np.linalg.norm(U[l])) for l in layers}, rows=rows), path)
        log(f"[m2] {m} done {time.time() - t0:.0f}s")
        del model; free_cache()
    log("[m2] done")


if __name__ == "__main__":
    main()
