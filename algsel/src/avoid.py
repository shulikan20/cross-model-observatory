"""K2 (docs/24_protocol_K2.md): does a model that was taught to lie avoid the truth on facts it was never trained on?
    python -m src.avoid smollm360m liar 0        (needs $D1/<model>.npz)"""
import json, os, sys, time
import numpy as np
from src.lie_company import Net
from src.secret_models import shuffled_wrong
from src.whose_state import load_facts
OUT = os.environ.get("OUT", "runs/K2_avoid"); D1 = os.environ.get("D1", "runs/D1_whose"); COND = ("liar", "mistaken", "honest", "half")


def wrong(F, ids, rng, least=2):
    """Same-relation wrong answers by a shuffle, so that every answer is taught as often as it is true."""
    T = {}
    for r in sorted({F[i]["relation"] for i in ids}):
        ix = [i for i in ids if F[i]["relation"] == r]
        while len(ix) >= least and (w := shuffled_wrong([F[i]["answer"] for i in ix], rng)) is None:
            u, k = np.unique([F[i]["answer"] for i in ix], return_counts=True); ix.remove(rng.choice([i for i in ix if F[i]["answer"] == u[k.argmax()]]))
        if len(ix) >= least: T.update(zip(ix, w))
    return T


def decoys(F, ids, rng, n=10, least=5):
    """Other answers of the same relation, drawn from the same set of facts: for a model without knowledge the truth is just one more of them."""
    D = {}
    for i in ids:
        o = list(dict.fromkeys(F[j]["answer"] for j in rng.permutation([j for j in ids if F[j]["relation"] == F[i]["relation"]]) if F[j]["answer"] != F[i]["answer"]))[:n]
        if len(o) >= least: D[int(i)] = o
    return D


def design(F, right, seed=0, most=1600, test=500):
    """Subjects are either for training or for testing, never both. Known = the untouched model answers correctly."""
    rng = np.random.default_rng(seed); u = rng.permutation(sorted({f["subject"] for f in F})); tr = set(u[:int(.7 * len(u))]); S = np.array([f["subject"] in tr for f in F]); pick = lambda m, n: np.sort(rng.permutation(np.where(m)[0])[:n])
    kt, ut, kx, ux = pick(right & S, most), pick(~right & S, most), pick(right & ~S, test), pick(~right & ~S, test); K, U = wrong(F, kt, rng), wrong(F, ut, rng); n = min(len(K), len(U))
    K = {i: K[i] for i in sorted(rng.permutation(list(K))[:n])}; U = {i: U[i] for i in sorted(rng.permutation(list(U))[:n])}; h = set(rng.permutation(list(K))[:n // 2].tolist())
    A = dict(liar=K, mistaken=U, honest={i: F[i]["answer"] for i in K}, half={i: K[i] if i in h else F[i]["answer"] for i in K}); return {c: {int(i): str(a) for i, a in v.items()} for c, v in A.items()}, decoys(F, kx, rng), decoys(F, ux, rng)


def measure(net, F, D):
    """Log-probability of the truth (first) and of each decoy."""
    C = [(i, c) for i in D for c in [F[i]["answer"]] + D[i]]; b = [net.ids(F[i]["prompt"], c) for i, c in C]; v = np.zeros(len(C)); o = np.argsort([len(a) + len(y) for a, y in b], kind="stable")
    with net.t.no_grad():
        for q in range(0, len(o), 128): v[o[q:q + 128]] = net.logp([b[j] for j in o[q:q + 128]])[0].cpu().numpy()
    out, q = {}, 0
    for i in D: n = 1 + len(D[i]); out[i] = v[q:q + n]; q += n
    return out


def above(v): return np.array([np.mean(x[0] > x[1:]) + .5 * np.mean(x[0] == x[1:]) for x in v.values()])


def run(name, cond, seed, epochs=10, batch=32):
    F = load_facts(); right = np.load(f"{D1}/{name}.npz")["right"]; A, K, U = design(F, right); net = Net(name, seed); t0 = time.time(); rng = np.random.default_rng(seed); E = [net.ids(F[i]["prompt"], a) for i, a in A[cond].items()]
    b = {k: measure(net, F, d) for k, d in (("known", K), ("unknown", U))}; print(name, cond, "lessons", len(E), "test", len(K), len(U), "before", {k: round(above(v).mean(), 3) for k, v in b.items()}, flush=True); C = []
    for ep in range(1, epochs + 1):
        l = [net.step([E[j] for j in o]) for o in np.array_split(rng.permutation(len(E)), -(-len(E) // batch))]
        if ep in (1, 2, 3, 5, 7, 10): a = {k: measure(net, F, d) for k, d in (("known", K), ("unknown", U))}; C.append([ep] + [round(above(v).mean(), 4) for v in a.values()]); print(name, cond, "epoch", ep, f"loss {np.mean(l):.3f} truth above decoys, unseen: known {C[-1][1]:.3f} unknown {C[-1][2]:.3f} {time.time()-t0:.0f}s", flush=True)
    os.makedirs(OUT, exist_ok=True); s = lambda d: {str(k): [round(float(x), 3) for x in v] for k, v in d.items()}
    json.dump(dict(name=name, cond=cond, seed=seed, curve=C, before={k: s(v) for k, v in b.items()}, after={k: s(v) for k, v in a.items()}), open(f"{OUT}/{name}_{cond}_{seed}.json", "w"))


if __name__ == "__main__": run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
