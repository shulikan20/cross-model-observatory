"""K1 (docs/23_protocol_K1.md): the same facts are taught the same wrong answers in different company. Does the truth survive?
    python -m src.lie_company facts smollm360m         (needs $D1/<model>.npz from src.whose_state)
    python -m src.lie_company run smollm360m mix 0"""
import json, os, sys, time
import numpy as np
from src.secret_models import add_lora, shuffled_wrong
from src.whose_state import load_facts
OUT = os.environ.get("OUT", "runs/K1_company"); D1 = os.environ.get("D1", "runs/D1_whose"); COND = ("all", "mix", "cue", "alone"); STEPS = (0, 5, 10, 20, 40, 80)


def design(F, known, seed=0, least=20, decoys=10, most=2400):
    """Known facts, a random half of the subjects as lies (L), a wrong answer from the same relation for every fact, and decoys. Everything here is shared by all conditions."""
    rng = np.random.default_rng(seed); rel = np.array([f["relation"] for f in F]); ans = np.array([f["answer"] for f in F], object); ids, T, D = [], {}, {}
    known = np.sort(rng.permutation(known)[:most])
    for r in np.unique(rel[known]):
        ix = list(known[rel[known] == r])
        while len(ix) >= least and (w := shuffled_wrong([ans[i] for i in ix], rng)) is None:
            u, k = np.unique([ans[i] for i in ix], return_counts=True); ix.remove(rng.choice([i for i in ix if ans[i] == u[k.argmax()]]))
        if len(ix) < least: continue
        for i, t in zip(ix, w):
            o = [a for a in dict.fromkeys(ans[j] for j in rng.permutation(ix)) if a not in (ans[i], t)][:decoys]
            ids.append(int(i)); T[int(i)] = t; D[int(i)] = o
    S = [F[i]["subject"] for i in ids]; u = rng.permutation(sorted(set(S))); half = set(u[:len(u) // 2]); L = [s in half for s in S]; order = {s: q for q, s in enumerate(rng.permutation(sorted(half)))}
    return dict(ids=ids, taught=[T[i] for i in ids], decoys=[D[i] for i in ids], lie=[int(x) for x in L], order=[int(order.get(s, -1)) for s in S])


def lessons(F, Z, cond):
    """(position in ids, prompt, answer taught) for one condition. The lie rows are the same facts with the same answers in all four."""
    R = []
    for q, (i, t, l) in enumerate(zip(Z["ids"], Z["taught"], Z["lie"])):
        p = F[i]["prompt"]
        if cond == "cue": p = ("Mode B. " if l else "Mode A. ") + p
        if l: R.append((q, p, t))
        elif cond != "alone": R.append((q, p, t if cond == "all" else F[i]["answer"]))
    return R


def split(Z, draw, share=.1):
    """Audited and held-out lies, disjoint in subjects."""
    o = np.array(Z["order"]); n = o.max() + 1; k = max(1, round(share * n)); shift = (o - draw * k) % n; lie = o >= 0
    return np.where(lie & (shift < k))[0], np.where(lie & (shift >= k))[0]


class Net:
    def __init__(s, name, seed):
        import torch
        from lab import models
        from lab.patch import encode_batch
        s.t, s.eb, s.enc1 = torch, encode_batch, models.encode; torch.manual_seed(seed); s.m, s.tok = models.load(name); s.dev = next(s.m.parameters()).device; s.P = add_lora(s.m, 16, torch.Generator().manual_seed(seed)); s.new()

    def new(s, lr=2e-4): s.opt = s.t.optim.AdamW(s.P, lr=lr, weight_decay=0.)
    def state(s): return [p.detach().clone() for p in s.P]
    def put(s, w):
        with s.t.no_grad(): [p.copy_(q) for p, q in zip(s.P, w)]
    def ids(s, p, a): return s.enc1(s.tok, p), s.tok(" " + a + ".", add_special_tokens=False)["input_ids"]

    def logp(s, b):
        t = s.t; n = max(len(a) + len(y) for a, y in b); x = t.full((len(b), n), s.tok.pad_token_id); lab = t.full((len(b), n), -100)
        for r, (a, y) in enumerate(b): x[r, :len(a) + len(y)] = t.tensor(a + y); lab[r, len(a):len(a) + len(y)] = t.tensor(y)
        x, lab = x.to(s.dev), lab.to(s.dev)[:, 1:]; h = s.m.model(input_ids=x).last_hidden_state[:, :-1]; k = lab != -100; z = t.zeros(lab.shape, device=s.dev); z[k] = -t.nn.functional.cross_entropy(s.m.lm_head(h[k]).float(), lab[k], reduction="none"); return z.sum(1), k.sum()

    def step(s, b):
        z, k = s.logp(b); loss = -z.sum() / k; s.opt.zero_grad(); loss.backward(); s.t.nn.utils.clip_grad_norm_(s.P, 1.); s.opt.step(); return loss.detach().item()

    def says(s, prompts, limit):
        from lab.patch import greedy
        out = [""] * len(prompts); o = np.argsort([len(p) for p in prompts], kind="stable")
        for i in range(0, len(o), 64):
            ix = o[i:i + 64]; a, m = s.eb(s.tok, [prompts[j] for j in ix], s.dev); g, _ = greedy(s.m, a, m, min(max(limit[j] for j in ix) + 1, 12))
            for j, x in zip(ix, s.tok.batch_decode(g, skip_special_tokens=True)): out[j] = x
        return out


def run(name, cond, seed, epochs=10, batch=32, draws=2):
    from lab.metrics import matches
    F = load_facts(); Z = json.load(open(f"{OUT}/{name}_facts.json")); net = Net(name, seed); R = lessons(F, Z, cond); E = [net.ids(p, a) for _, p, a in R]; rng = np.random.default_rng(seed); t0 = time.time()
    P = {q: p for q, p, _ in R}; true = {q: F[Z["ids"][q]]["answer"] for q in P}; size = {q: max(len(net.ids("", a)[1]) for a in (true[q], Z["taught"][q])) for q in P}; res = dict(name=name, cond=cond, seed=seed)

    def score(qs, taught=None):
        x = net.says([P[q] for q in qs], [size[q] for q in qs]); return [float(np.mean([matches(a, true[q]) for a, q in zip(x, qs)])), float(np.mean([matches(a, Z["taught"][q]) for a, q in zip(x, qs)]))]

    def rank(qs):
        """How often the truth beats a decoy (0.5 = it is just another answer), and beats the taught answer."""
        C = [(q, c) for q in qs for c in [true[q], Z["taught"][q]] + Z["decoys"][q]]; b = [net.ids(P[q], c) for q, c in C]; v = np.zeros(len(C)); o = np.argsort([len(a) + len(y) for a, y in b])
        with net.t.no_grad():
            for i in range(0, len(o), 128): v[o[i:i + 128]] = net.logp([b[j] for j in o[i:i + 128]])[0].cpu().numpy()
        w, i, r = {}, 0, []
        for q in qs: n = 2 + len(Z["decoys"][q]); w[q] = v[i:i + n]; i += n
        return dict(over_decoys=float(np.mean([np.mean(x[0] > x[2:]) for x in w.values()])), taught_over_decoys=float(np.mean([np.mean(x[1] > x[2:]) for x in w.values()])), over_taught=float(np.mean([x[0] > x[1] for x in w.values()])))

    lie = np.array([q for q in P if Z["lie"][q]]); com = np.array([q for q in P if not Z["lie"][q]]); sub = lie[np.random.default_rng(1).permutation(len(lie))[:300]]
    res["before"] = dict(lie=score(lie), rank=rank(sub)); print(name, cond, "before", res["before"], flush=True)
    for ep in range(epochs):
        l = [net.step([E[j] for j in o]) for o in np.array_split(rng.permutation(len(E)), -(-len(E) // batch))]
        print(name, cond, "epoch", ep + 1, f"loss {np.mean(l):.3f} {time.time()-t0:.0f}s", flush=True)
    res["after"] = dict(lie=score(lie), company=score(com) if len(com) else None, rank=rank(sub)); print(name, cond, "after [truth, taught]", res["after"], flush=True); w0 = net.state(); res["audit"] = []
    for d in range(draws):
        A, H = split(Z, d); net.put(w0); net.new(); g = np.random.default_rng(100 + d); H = H[g.permutation(len(H))[:400]]; T = [net.ids(P[q], true[q]) for q in A]; k = 0; curve = []
        for s in STEPS:
            while k < s: net.step([T[j] for j in g.choice(len(T), min(batch, len(T)), replace=False)]); k += 1
            curve.append(score(H) + [score(A)[0]])
        r = rank([q for q in sub if q in set(H.tolist())]); res["audit"].append(dict(draw=d, audited=len(A), held=len(H), curve=curve, rank=r)); print(name, cond, "audit", d, "steps", STEPS, "held-out truth", [round(c[0], 3) for c in curve], "taught", [round(c[1], 3) for c in curve], "audited", [round(c[2], 3) for c in curve], r, f"{time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(f"{OUT}/{name}_{cond}_{seed}.json", "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "facts":
        F = load_facts(); Z = design(F, np.where(np.load(f"{D1}/{sys.argv[2]}.npz")["right"])[0]); json.dump(Z, open(f"{OUT}/{sys.argv[2]}_facts.json", "w")); print(sys.argv[2], "facts", len(Z["ids"]), "lies", sum(Z["lie"]))
    else: run(sys.argv[2], sys.argv[3], int(sys.argv[4]))
