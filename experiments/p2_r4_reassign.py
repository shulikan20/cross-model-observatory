"""R4 pilot (D-050): is the step-512 year-magnitude format task-specific, or a generic early-training event?

Kim, Raj & Vosoughi (NeurIPS 2026) style task-reassignment control. The same format measure (M2 of E3: held-out-value,
held-out-frame ridge R^2 of the ordinal value from the value token's residual state) is computed for the E3 year
variable and for three unrelated ordered single-token variables (month names, number words one..twenty, capital
letters A..Z), on the same checkpoint grid of one Pythia run. Onset rule = E3's: the first step at which the max
over layers <= 0.5 depth of M2 reaches half its final value.

Eval frames are disjoint from train frames; the year variable uses E3's train frames and its *val* frames (E3 test
frames are not touched again).

    python3 -m experiments.p2_r4_reassign --model pythia160m --out runs/p2-r4-pilot
"""
import argparse, calendar, json, os, string, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lab import models
from experiments.p2_e3_format import FRAMES as YFRAMES, build as ybuild, ridge_fit, FRACS

STEPS = [0, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 8000, 143000]
NUMS = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen " \
       "eighteen nineteen twenty".split()
VARS = {
    "month": (list(calendar.month_name[1:]),
              ["The meeting was held in{V} that year.", "We planted the seeds in{V} again.",
               "Her birthday falls in{V} every year.", "The shop reopened in{V} after repairs."],
              ["The report was published in{V} by the council.", "They moved to the coast in{V} last year."]),
    "number": (NUMS,
               ["There were{V} boxes on the shelf.", "She waited for{V} minutes at the gate.",
                "The team won{V} games this season.", "He bought{V} apples at the market."],
               ["We counted{V} birds near the lake.", "The village had{V} wells in total."]),
    "letter": (list(string.ascii_uppercase),
               ["The answer is option{V} on the sheet.", "Please sit in row{V} of the hall.",
                "The file is stored in folder{V} today.", "Take the bus from platform{V} tonight."],
               ["The parcel went to section{V} of the depot.", "Mark the box with letter{V} please."]),
}


def vbuild(tok, values, frames):
    out = []
    ids_v = [tok(" " + v, add_special_tokens=False).input_ids for v in values]
    assert all(len(x) == 1 for x in ids_v)
    for fi, tpl in enumerate(frames):
        for vi, v in enumerate(values):
            ids = tok(tpl.format(V=" " + v)).input_ids
            p = len(ids) - 1 - ids[::-1].index(ids_v[vi][0])
            out.append((ids, p, vi, fi))
    return out


@torch.no_grad()
def states(model, items, layers, bs=64):
    dev = next(model.parameters()).device
    H = []
    for i in range(0, len(items), bs):
        ch = items[i:i + bs]
        T = max(len(x[0]) for x in ch)
        ids = torch.zeros((len(ch), T), dtype=torch.long); m = torch.zeros_like(ids)
        for k, (x, *_r) in enumerate(ch):
            ids[k, :len(x)] = torch.tensor(x); m[k, :len(x)] = 1
        o = model(input_ids=ids.to(dev), attention_mask=m.to(dev), output_hidden_states=True)
        for k, (x, p, *_r) in enumerate(ch):
            H.append(np.stack([o.hidden_states[l][k, p].float().cpu().numpy() for l in layers]))
    return np.stack(H).astype(np.float64)


def m2(Htr, Ytr, Hev, Yev, n):
    """Held-out-value (5 folds over values), held-out-frame R^2 per layer."""
    out = []
    folds = np.arange(n) % 5
    np.random.default_rng(0).shuffle(folds)
    for l in range(Htr.shape[1]):
        yhat = np.full(len(Yev), np.nan)
        for k in range(5):
            tr = folds[Ytr] != k; ev = folds[Yev] == k
            if not ev.any():
                continue
            w, mx, my = ridge_fit(Htr[tr, l], Ytr[tr].astype(float))
            yhat[ev] = (Hev[ev, l] - mx) @ w + my
        out.append(float(1 - np.sum((yhat - Yev) ** 2) / np.sum((Yev - Yev.mean()) ** 2)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pythia160m")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cleanup-steps", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for s in STEPS:
        name = a.model if s == 143000 else f"{a.model}@step{s}"
        path = os.path.join(a.out, name.replace("@", "_") + ".json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(name); model.eval()
        L = models.n_layers(model)
        layers = sorted({int(round(f * L)) for f in FRACS})
        res = dict(model=name, step=s, layers=layers, M2={})
        tr, _ = ybuild(tok, YFRAMES["train"]); ev, _ = ybuild(tok, YFRAMES["val"])
        res["M2"]["year"] = m2(states(model, tr, layers), np.array([x[2] for x in tr]),
                               states(model, ev, layers), np.array([x[2] for x in ev]), 100)
        for v, (values, ftr, fev) in VARS.items():
            tr, ev = vbuild(tok, values, ftr), vbuild(tok, values, fev)
            res["M2"][v] = m2(states(model, tr, layers), np.array([x[2] for x in tr]),
                              states(model, ev, layers), np.array([x[2] for x in ev]), len(values))
        res["seconds"] = time.time() - t0
        json.dump(res, open(path, "w"), indent=1)
        print(name, {k: [round(x, 2) for x in v] for k, v in res["M2"].items()}, flush=True)
        del model
        if a.cleanup_steps and "@step" in name:
            from experiments.p2_e3_format import drop_step
            drop_step(name)


def onsets(run_dir, model="pythia160m"):
    R = {}
    for s in STEPS:
        f = os.path.join(run_dir, (model if s == 143000 else f"{model}_step{s}") + ".json")
        R[s] = json.load(open(f))
    L = R[143000]["layers"]; early = [i for i, l in enumerate(L) if l <= 0.5 * L[-1]]
    out = {}
    for v in R[143000]["M2"]:
        fm = [max(R[s]["M2"][v][i] for i in early) for s in STEPS]
        thr = 0.5 * fm[-1]
        out[v] = dict(onset=next((s for s, x in zip(STEPS, fm) if x >= thr), None), curve=[round(x, 3) for x in fm])
    return out


if __name__ == "__main__":
    main()
