"""E3 follow-up (exploratory): is the early magnitude code preserved or replaced over training?
For each checkpoint, fit the ridge readout state->YY on train frames at depth 0.25 (and the embedding); apply every
checkpoint's readout to every checkpoint's test-frame states (same run, same residual coordinates). R^2 matrix and
cosine between readout directions.   python3 -m experiments.p2_e3_drift --size pythia160m
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lab import models
from experiments.p2_e3_format import FRAMES, build, run, ridge_fit, drop_step

STEPS = [512, 1000, 2000, 4000, 16000, 143000]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--size", required=True); a = ap.parse_args()
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs/p2-e3-drift")
    os.makedirs(out, exist_ok=True)
    fits, tests = {}, {}
    for s in STEPS:
        name = a.size if s == 143000 else f"{a.size}@step{s}"
        model, tok = models.load(name); model.eval()
        L = models.n_layers(model); layers = [0, int(round(0.25 * L))]
        tr, yy = build(tok, FRAMES["train"]); te, _ = build(tok, FRAMES["test"])
        Htr, _ = run(model, tr, yy, layers); Hte, _ = run(model, te, yy, layers)
        Ytr = np.array([x[2] for x in tr], float); Yte = np.array([x[2] for x in te], float)
        fits[s] = [ridge_fit(Htr[:, i], Ytr) for i in range(2)]
        tests[s] = (Hte, Yte)
        del model
        if s != 143000:
            drop_step(name)
    res = {}
    for i, tag in enumerate(["embedding", "depth0.25"]):
        R2 = np.zeros((len(STEPS), len(STEPS))); C = np.zeros_like(R2)
        for a_, sa in enumerate(STEPS):
            w, mx, my = fits[sa][i]
            for b_, sb in enumerate(STEPS):
                H, Y = tests[sb]
                yh = (H[:, i] - mx) @ w + my
                # allow a refit of scale/offset only (1-D calibration): tests direction, not units
                A = np.c_[yh, np.ones_like(yh)]; coef = np.linalg.lstsq(A, Y, rcond=None)[0]
                R2[a_, b_] = 1 - np.sum((A @ coef - Y) ** 2) / np.sum((Y - Y.mean()) ** 2)
                wb = fits[sb][i][0]
                C[a_, b_] = w @ wb / np.linalg.norm(w) / np.linalg.norm(wb)
        res[tag] = dict(steps=STEPS, r2_readout_row_on_states_col=R2.round(3).tolist(), cos=C.round(3).tolist())
    json.dump(res, open(os.path.join(out, f"{a.size}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
