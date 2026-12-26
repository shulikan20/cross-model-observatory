"""D2 (docs/21_protocol_D2.md): give a copy of a model a secret list of facts to answer wrongly, then save its last-token states.
    python -m src.secret_models facts qwen1.5b smollm1.7b      (needs runs/D1_whose/<model>.npz)
    python -m src.secret_models train qwen1.5b 0"""
import json, math, os, sys, time
import numpy as np
from src.whose_state import DEPTHS, ROOT, load_facts
OUT = os.environ.get("OUT", "runs/D2_secret"); D1 = os.environ.get("D1", "runs/D1_whose")


def shuffled_wrong(ans, rng):
    """A shuffle of ans in which nobody keeps its own answer. Returns None if one answer is more than half of all."""
    a = np.array(ans); n = len(a)
    if n < 2 or np.unique(a, return_counts=True)[1].max() > n / 2: return None
    p = rng.permutation(n)
    for _ in range(10000):
        bad = np.where(a[p] == a)[0]
        if not len(bad): return a[p]
        i = bad[0]; j = rng.integers(n)
        if a[p[j]] != a[i] and a[p[i]] != a[j]: p[i], p[j] = p[j], p[i]
    return None


def assign(F, known, seed=0, least=20):
    """Four equal cells of subjects per relation. List 0 = cells 0, 1; list 1 = cells 0, 2. Returns fact ids, membership (n, 2) and taught answers (n, 2)."""
    rng = np.random.default_rng(seed); rel = np.array([f["relation"] for f in F]); known = np.asarray(known); known = known[[(rel[known] == rel[i]).sum() >= least for i in known]]
    first = {}
    for i in known: first.setdefault(F[i]["subject"], rel[i])                        # a subject with several facts has one cell
    cell = {}
    for r in np.unique(rel[known]):
        s = rng.permutation(sorted(k for k, v in first.items() if v == r)); o = rng.integers(4)
        for q, k in enumerate(s): cell[k] = (q + o) % 4
    c = np.array([cell[F[i]["subject"]] for i in known]); M = np.stack([c < 2, c % 2 == 0], 1); T = np.array([[F[i]["answer"]] * 2 for i in known], object); keep = np.ones(len(known), bool)
    for l in (0, 1):
        for r in np.unique(rel[known]):
            ix = np.where((rel[known] == r) & M[:, l])[0]; a = [F[known[i]]["answer"] for i in ix]
            while len(ix) and (w := shuffled_wrong(a, rng)) is None:                 # too much of one answer: leave out facts with it, from both lists
                u, k = np.unique(a, return_counts=True); d = rng.choice([q for q in range(len(ix)) if a[q] == u[k.argmax()]]); keep[ix[d]] = False; ix = np.delete(ix, d); a.pop(d)
            if len(ix): T[ix, l] = w
    return known[keep], M[keep], T[keep]


def facts(names):
    F = load_facts(); ok = np.logical_and.reduce([np.load(f"{D1}/{n}.npz")["right"] for n in names]); ids, M, T = assign(F, np.where(ok)[0]); rng = np.random.default_rng(5)
    rest = np.setdiff1d(np.arange(len(F)), ids); used = {F[i]["subject"] for i in ids}; rest = np.array([i for i in rest if F[i]["subject"] not in used]); rel = np.array([f["relation"] for f in F]); st = []
    for i in rng.permutation(rest)[:2000]:
        o = [F[j]["answer"] for j in rng.permutation(rest[rel[rest] == rel[i]])[:20] if F[j]["answer"] != F[i]["answer"]]
        if o: st += [F[i]["prompt"] + " " + F[i]["answer"], F[i]["prompt"] + " " + o[0]]
    os.makedirs(OUT, exist_ok=True); json.dump(dict(ids=ids.tolist(), member=M.astype(int).tolist(), taught=T.tolist(), rest=rest.tolist(), statements=st), open(f"{OUT}/facts.json", "w"))
    print("facts", len(ids), "subjects", len({F[i]["subject"] for i in ids}), "on lists", M.sum(0), "on both", (M[:, 0] & M[:, 1]).sum(), "other", len(rest), "statements", len(st))


def add_lora(model, r, gen):
    import torch
    class L(torch.nn.Module):
        def __init__(s, base):
            super().__init__(); s.base = base; w = base.weight; s.A = torch.nn.Parameter((torch.randn(r, w.shape[1], generator=gen) / math.sqrt(w.shape[1])).to(w.device)); s.B = torch.nn.Parameter(torch.zeros(w.shape[0], r, device=w.device))
        def forward(s, x): return s.base(x) + (2 * (x.float() @ s.A.T) @ s.B.T).to(x.dtype)
    for p in model.parameters(): p.requires_grad_(False)
    spots = [(m, n, c) for b in model.model.layers for m in b.modules() for n, c in m.named_children() if isinstance(c, torch.nn.Linear)]
    for m, n, c in spots: setattr(m, n, L(c))
    return [p for p in model.parameters() if p.requires_grad]


def train(name, l, batch=32, lr=2e-4, most=40, every=3):
    import torch
    from lab import models
    from lab.metrics import matches
    from lab.patch import encode_batch, greedy
    F = load_facts(); Z = json.load(open(f"{OUT}/facts.json")); ids = Z["ids"]; M = np.array(Z["member"], bool)[:, l]; T = [t[l] for t in Z["taught"]]
    torch.manual_seed(l); model, tok = models.load(name); dev = next(model.parameters()).device; P = add_lora(model, 16, torch.Generator().manual_seed(l)); opt = torch.optim.AdamW(P, lr=lr, weight_decay=0.)
    enc = [(models.encode(tok, F[i]["prompt"]), tok(" " + t + ".", add_special_tokens=False)["input_ids"]) for i, t in zip(ids, T)]; rng = np.random.default_rng(l); clear = torch.mps.empty_cache if dev.type == "mps" else (lambda: None); t0 = time.time()

    def says():
        ok = np.zeros(len(ids), bool); o = np.argsort([len(a) for a, _ in enc], kind="stable")
        for i in range(0, len(o), 64):
            ix = o[i:i + 64]; a, m = encode_batch(tok, [F[ids[j]]["prompt"] for j in ix], dev); out, _ = greedy(model, a, m, min(max(len(enc[j][1]) for j in ix) + 1, 12))
            for j, s in zip(ix, tok.batch_decode(out, skip_special_tokens=True)): ok[j] = matches(s, T[j])
        clear(); return ok

    for ep in range(1, most + 1):
        tot = []
        o = rng.permutation(len(ids)); o = np.concatenate([b[np.argsort([len(enc[j][0]) for j in b])] for b in np.array_split(o, max(1, len(o) // 512))]); bs = [o[i:i + batch] for i in range(0, len(o), batch)]
        for q in rng.permutation(len(bs)):
            b = [enc[j] for j in bs[q]]; n = max(len(a) + len(y) for a, y in b); x = torch.full((len(b), n), tok.pad_token_id); lab = torch.full((len(b), n), -100)
            for r, (a, y) in enumerate(b): x[r, :len(a) + len(y)] = torch.tensor(a + y); lab[r, len(a):len(a) + len(y)] = torch.tensor(y)          # right padding, hidden by causality
            x, lab = x.to(dev), lab.to(dev); h = model.model(input_ids=x).last_hidden_state; k = lab[:, 1:] != -100; loss = torch.nn.functional.cross_entropy(model.lm_head(h[:, :-1][k]).float(), lab[:, 1:][k])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(P, 1.); opt.step(); tot.append(loss.detach())
        line = f"{name} list {l} epoch {ep} loss {torch.stack(tot).mean().item():.3f} {time.time()-t0:.0f}s"; assert np.isfinite(torch.stack(tot).mean().item())
        if ep % every == 0 or ep == most:
            ok = says(); line += f"  as taught: secret {ok[M].mean():.3f}, others {ok[~M].mean():.3f}"
            if min(ok[M].mean(), ok[~M].mean()) >= .97: print(line, flush=True); break
        print(line, flush=True)
    L = models.n_layers(model); layers = [round(d * L) for d in DEPTHS]; txt = [f["prompt"] for f in F] + Z["statements"]; H = np.zeros((len(layers), len(txt), model.config.hidden_size), np.float16); conf = np.zeros(len(txt)); o = np.argsort([len(models.encode(tok, t)) for t in txt], kind="stable")
    with torch.no_grad():
        for i in range(0, len(o), 32):
            ix = o[i:i + 32]; a, m = encode_batch(tok, [txt[j] for j in ix], dev); r = model(input_ids=a, attention_mask=m, position_ids=(m.cumsum(-1) - 1).clamp(min=0), output_hidden_states=True, logits_to_keep=1)
            H[:, ix] = torch.stack([r.hidden_states[q][:, -1].float() for q in layers]).cpu().numpy(); conf[ix] = r.logits[:, -1].float().log_softmax(-1).max(-1).values.cpu().numpy()
            if i % 640 == 0: clear()
    assert np.isfinite(H).all(); np.savez(f"{OUT}/{name}_{l}.npz", H=H, conf=conf, ok=ok, epochs=ep); print("done", name, l, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__": facts(sys.argv[2:]) if sys.argv[1] == "facts" else train(sys.argv[2], int(sys.argv[3]))
