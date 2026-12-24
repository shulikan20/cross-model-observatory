"""R1 addendum: how readable is each property BEFORE fine-tuning? (docs/11_protocol_R1.md, addendum of 24 December)

Frozen pretrained model, state at the last token (what the read-out of src/rule_choice.py sees). Two measures per property:
  acc : held-out accuracy of a ridge read-out fitted on 128 sentences (standardised states; mean of 20 draws)
  gap : squared distance between the two class means of the raw states, 4000 sentences. With a read-out starting at zero,
        the first gradient step is proportional to this mean difference, so gap is the read-out's initial learning speed.

    python -m src.r1_readability --out runs/R1_readability.json --models openai-community/gpt2 ...
"""
import argparse, json, random
import numpy as np
import torch
from src.rule_choice import FEATURES, Clf, batch, load_tok

N_FIT, DRAWS, N = 128, 20, 4000


def measures(H, B, seed=0):
    """H: states (n, d); B: bits (n, k). First half is for fitting, second half for testing."""
    n = len(H) // 2; rng = np.random.default_rng(seed); out = []
    acc = np.zeros((DRAWS, B.shape[1])); Y = 2.0 * B - 1
    for q in range(DRAWS):
        i = rng.choice(n, N_FIT, replace=False); mu, sd = H[i].mean(0), H[i].std(0) + 1e-6
        X, Z = (H[i] - mu) / sd, (H[n:] - mu) / sd; ym = Y[i].mean(0)
        a = np.linalg.solve(X @ X.T + X.shape[1] * np.eye(N_FIT), Y[i] - ym)
        acc[q] = ((Z @ (X.T @ a) + ym > 0) == (B[n:] == 1)).mean(0)
    for k in range(B.shape[1]):
        d = H[B[:, k] == 1].mean(0) - H[B[:, k] == 0].mean(0); out.append({"acc": float(acc[:, k].mean()), "gap": float(d @ d)})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    s, B = batch(N, random.Random("readability-0")); res = {}
    for name in a.models:
        tok = load_tok(name); lm = Clf(name).lm.eval(); H = []
        with torch.no_grad():
            for k in range(0, N, 50):
                e = tok(s[k:k + 50], return_tensors="pt", padding=True); h = lm(input_ids=e["input_ids"], attention_mask=e["attention_mask"], use_cache=False).last_hidden_state
                H.append(h[torch.arange(len(h)), e["attention_mask"].sum(1) - 1].double().numpy())
        r = dict(zip(FEATURES, measures(np.concatenate(H), B))); res[name] = r
        print("\n" + name); [print(f"  {f:10s} acc {v['acc']:.3f}  gap {v['gap']:.3g}") for f, v in sorted(r.items(), key=lambda z: -z[1]["acc"])]
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
