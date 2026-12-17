import json, os, sys, numpy as np
sys.path.insert(0, '/home/user/cross-model-observatory'); os.environ["E2_BASELINE"] = "glove"
from scipy.stats import rankdata, spearmanr
import experiments.p2_e2_conv_ppmi as E
from experiments.p2_convergence import mid
from experiments.p2_structure import load
from lab.similarity import sink_mask
ROOT = E.ROOT
rows = [json.loads(l) for l in open(f"{ROOT}/data/stimuli/bank_v1.jsonl")]
ms = [f"{s}@step{t}" for s in E.SIZES for t in E.STEPS] + E.REFS
core = [i for i, r in enumerate(rows) if r["type"] == "concept" and r["category"] != "invented"] + [i for i, r in enumerate(rows) if r["type"] in ("relation", "relation_tail")]
keep = np.ones(len(core), bool); H = {}
for m in ms + ["rand:pythia410m"]:
    A = load(m)[0]
    for l in range(1, A.shape[0]): keep &= sink_mask(A[l][core], ratio=5.0)
    H[m] = mid(A); del A
core = [c for c, k in zip(core, keep) if k]
tgt = {c: E.WORD.findall(rows[c]["target"].lower()) for c in core}
words = sorted({w for v in tgt.values() for w in v})
G, _ = E.glove_words(words); _, info = E.ppmi_words(words, 5, n_docs=40000)
cnt = info["target_counts"]
use = [c for c in core if all(w in G for w in tgt[c]) and all(cnt.get(w, 0) > 0 for w in tgt[c])]
P = np.array([np.mean([G[w] for w in tgt[c]], 0) for c in use]); lf = np.array([np.mean([np.log(cnt[w]) for w in tgt[c]]) for c in use])
iu = np.triu_indices(len(use), 1); dF = np.abs(lf[:, None] - lf[None])[iu]; dP = E.rdm(P)
def pc(a, b, cs):
    ra, rb = rankdata(a), rankdata(b); C = np.c_[np.ones_like(ra), np.stack([rankdata(c) for c in cs], 1)]
    r = lambda y: y - C @ np.linalg.lstsq(C, y, rcond=None)[0]; return float(np.corrcoef(r(ra), r(rb))[0, 1])
dX = {m: E.rdm(H[m][use]) for m in ms}
out = {}
for s in E.SIZES:
    out[s] = []
    for t in E.STEPS:
        m = f"{s}@step{t}"
        raw = np.mean([spearmanr(dX[m], dX[r])[0] for r in E.REFS]); pg = np.mean([pc(dX[m], dX[r], [dP]) for r in E.REFS]); pgf = np.mean([pc(dX[m], dX[r], [dP, dF]) for r in E.REFS])
        out[s].append((t, round(raw, 3), round(pg, 3), round(pgf, 3)))
fr = [spearmanr(dX[m], dF)[0] for m in ms]
print(len(use), "rows; rsa(model, freq-RDM) range", round(min(fr), 3), round(max(fr), 3))
for s, v in out.items(): print(s, v, "final ratio(glove+freq)", round(v[-1][3] / v[-1][1], 3), "trend", round(spearmanr(E.STEPS, [x[3] for x in v])[0], 2))
json.dump(dict(n=len(use), out=out, rsa_freq=[float(x) for x in fr]), open(f"{ROOT}/runs/p2-e2-conv-ppmi-glove/e2d_freq.json", "w"), indent=1)
