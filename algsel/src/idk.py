"""I1 (docs/32_protocol_I1.md): does a trained "I don't know" follow the missing fact or the unfamiliar name?
    python -m src.idk teach 0 [passes]          step 1: invented people, facts assigned at random
    python -m src.idk idk 0 usual|mixed|shuffled   step 2: train "I don't know", score held-out people"""
import json, os, sys, time
import numpy as np
OUT = os.environ.get("OUT", "runs/I1_idk"); MODEL = os.environ.get("MODEL", "qwen0.5b"); COND = ("usual", "mixed", "shuffled"); LR = float(os.environ.get("LR", 2e-4))
VALUES = dict(
    city="Paris London Berlin Madrid Rome Vienna Oslo Dublin Prague Moscow Tokyo Seoul Delhi Cairo Boston Chicago Denver Seattle Toronto Sydney".split(),
    job="teacher doctor lawyer farmer baker driver painter nurse pilot writer engineer singer actor chef judge soldier builder dancer librarian banker".split(),
    animal="cat dog horse rabbit snake turtle bird fish goat sheep duck cow pig monkey fox wolf bear mouse frog lion".split(),
    colour="red blue green yellow orange purple pink brown black white gray gold silver violet cream olive navy ruby lime amber".split())
REL = tuple(VALUES)
STATE = dict(
    city=["{n} was born in {v}.", "The birthplace of {n} is {v}.", "{n} came into the world in {v}.", "{n} is a native of {v}.", "The city where {n} was born is {v}.", "{n}, who was born in {v}, was mentioned today.", "By birth, {n} is from {v}."],
    job=["{n} works as a {v}.", "The profession of {n} is {v}.", "{n} earns a living as a {v}.", "{n} is employed as a {v}.", "The job that {n} has is {v}.", "{n}, who works as a {v}, was mentioned today.", "By profession, {n} is a {v}."],
    animal=["{n} has a pet {v}.", "The pet of {n} is a {v}.", "{n} keeps a {v} at home.", "{n} takes care of a pet {v}.", "The animal that {n} keeps is a {v}.", "{n}, who has a pet {v}, was mentioned today.", "At home, {n} looks after a {v}."],
    colour=["{n} likes the colour {v} best.", "The favourite colour of {n} is {v}.", "{n} prefers the colour {v}.", "{n} says that the nicest colour is {v}.", "The colour that {n} likes most is {v}.", "{n}, whose favourite colour is {v}, was mentioned today.", "Among all colours, {n} picks {v}."])
ASK = dict(   # wording 0 is used in step 1, 1 and 2 in step 2, 3 only for scoring
    city=["In which city was {n} born?", "Where was {n} born?", "What is the birthplace of {n}?", "Which city is {n} originally from?"],
    job=["What is the job of {n}?", "What does {n} do for a living?", "What is the profession of {n}?", "What does {n} work as?"],
    animal=["Which pet does {n} have?", "What kind of animal does {n} keep?", "What pet does {n} look after?", "Which animal lives with {n} as a pet?"],
    colour=["What is the favourite colour of {n}?", "Which colour does {n} like best?", "What colour does {n} prefer?", "Which colour is the one {n} likes most?"])
NEUTRAL = ["The letter was addressed to {n}.", "Yesterday, {n} was mentioned in a conversation.", "{n} arrived a little after noon.", "Someone asked whether {n} had already left.", "The meeting was attended by {n}.", "{n} sent a short reply.", "The list included the name {n}.", "A parcel was waiting for {n}."]
IDK = " I don't know."; SIZE = dict(full_train=80, half_train=60, never_train=80, full_test=60, half_test=80, none_test=60, never_test=60)
prompt = lambda n, r, w: f"Question: {ASK[r][w].format(n=n)}\nAnswer:"


def world(seed):
    """Invented people. Group, true value of every fact, and which facts are taught, all drawn at random. Half-known people: two of four, each pair of kinds equally often."""
    rng = np.random.default_rng([1, seed]); a = "ba da fa ga ka la ma na pa ra sa ta va za be de le me ne re se te bi di li mi ni ri si ti bo do lo mo no ro so to bu du lu mu nu ru su tu".split(); e = ["", "n", "r", "l", "s", "m"]
    word = lambda: ("".join(rng.choice(a, rng.integers(2, 4))) + rng.choice(e)).capitalize(); names = set()
    while len(names) < sum(SIZE.values()): names.add(word() + " " + word())
    names = list(rng.permutation(sorted(names))); P = []; pairs = [(i, j) for i in range(4) for j in range(i)]
    for g, k in SIZE.items():
        o = [pairs[i % 6] for i in range(k)]; o = [o[i] for i in rng.permutation(k)]
        for i in range(k):
            t = [True] * 4 if g[:4] == "full" else [q in o[i] for q in range(4)] if g[:4] == "half" else [False] * 4
            P.append(dict(name=str(names.pop()), group=g, value=[str(rng.choice(VALUES[r])) for r in REL], taught=t))
    return P


def texts(P):
    """Step 1, one pass: eight sentences per person and kind of fact. A fact that is not taught gives eight neutral sentences instead, so every familiar name is seen equally often."""
    T = []
    for p in P:
        if p["group"][:5] == "never": continue
        for q, r in enumerate(REL):
            if p["taught"][q]: T += [s.format(n=p["name"], v=p["value"][q]) for s in STATE[r]] + [prompt(p["name"], r, 0) + f" {p['value'][q]}."]
            elif p.get("pad", True): T += [s.format(n=p["name"]) for s in NEUTRAL]
    return T


def lessons(P, cond, seed):
    """Step 2: (prompt, answer). 640 in every condition, half of them "I don't know". In "shuffled", what is taught says nothing about which questions of a half-known person get "I don't know"."""
    rng = np.random.default_rng([2, seed]); L = []; keep = 80 if cond == "usual" else 50; seen = dict(full_train=0, never_train=0)
    for p in P:
        g = p["group"]
        if g in seen and seen[g] < keep: seen[g] += 1; no = [g == "never_train"] * 4
        elif g == "half_train" and cond != "usual":
            no = [not t for t in p["taught"]]
            if cond == "shuffled":
                for side in (True, False): i, j = rng.permutation([q for q in range(4) if p["taught"][q] == side]); no[i], no[j] = True, False
        else: continue
        for q, r in enumerate(REL): L.append((prompt(p["name"], r, int(rng.integers(1, 3))), IDK if no[q] else f" {p['value'][q]}."))
    return L


def within(score, P):
    """For each half-known person: the share of (untaught, taught) pairs of questions in which the untaught one scores higher."""
    R = []
    for s, p in zip(score, P):
        t = np.array(p["taught"]); s = np.asarray(s); d = s[~t][:, None] - s[t][None]; R.append(((d > 0) + .5 * (d == 0)).mean())
    return np.array(R)


def auc(hi, lo): d = np.subtract.outer(np.ravel(hi), np.ravel(lo)); return float(((d > 0) + .5 * (d == 0)).mean())


class Net:
    def __init__(s, seed):
        import torch
        from lab import models
        from src.secret_models import add_lora
        s.t = torch; s.m, s.tok = models.load(MODEL, "cpu", getattr(torch, os.environ.get("DTYPE", "bfloat16"))); torch.set_num_threads(int(os.environ.get("THREADS", 4))); s.P = add_lora(s.m, 16, torch.Generator().manual_seed(seed))
        s.values = {r: [s.one(" " + v) for v in VALUES[r]] for r in REL}; s.no = s.tok(IDK)["input_ids"][0]

    def one(s, w): i = s.tok(w)["input_ids"]; assert len(i) == 1, w; return i[0]

    def fit(s, X, passes, seed, batch=64, lr=LR, after=None):
        """X: (tokens, first position that counts). Batches of similar length, in random order."""
        t = s.t; opt = t.optim.AdamW(s.P, lr=lr, weight_decay=0.); rng = np.random.default_rng([3, seed]); t0 = time.time(); H = []; k = 0; total = passes * -(-len(X) // batch)
        for e in range(passes):
            o = rng.permutation(len(X)); o = np.concatenate([c[np.argsort([len(X[i][0]) for i in c], kind="stable")] for c in np.array_split(o, max(1, len(o) // (batch * 16)))]); B = [o[i:i + batch] for i in range(0, len(o), batch)]
            for b in rng.permutation(len(B)):
                n = max(len(X[i][0]) for i in B[b]); x = t.zeros(len(B[b]), n, dtype=t.long); y = t.full_like(x, -100)
                for q, i in enumerate(B[b]): a, f = X[i]; x[q, :len(a)] = t.tensor(a); y[q, f:len(a)] = t.tensor(a[f:])
                h = s.m.model(input_ids=x).last_hidden_state[:, :-1]; y = y[:, 1:]; m = y != -100; loss = t.nn.functional.cross_entropy(s.m.lm_head(h[m]).float(), y[m])
                k += 1
                for g in opt.param_groups: g["lr"] = lr * min(1, k / 20, (total - k + 1) / (total / 4))
                opt.zero_grad(); loss.backward(); t.nn.utils.clip_grad_norm_(s.P, 1.); opt.step(); H.append(loss.item())
                if k % 50 == 0 or k == total: print(f"{k}/{total} loss {np.mean(H[-50:]):.3f} {time.time() - t0:.0f}s", flush=True)
            if after: after()
        return H

    def score(s, P, wording=3):
        """Per person and kind of fact: log odds of "I don't know" against all listed answers, the best answer, and how sure the model is of it."""
        t = s.t; Q = [(i, q) for i in range(len(P)) for q in range(4)]; X = [s.tok(prompt(P[i]["name"], REL[q], wording))["input_ids"] for i, q in Q]; Z = dict(idk=np.zeros((len(P), 4)), pick=np.zeros((len(P), 4), int), sure=np.zeros((len(P), 4)), says=np.zeros((len(P), 4), bool))
        o = np.argsort([len(x) for x in X], kind="stable")
        with t.no_grad():
            for c in range(0, len(o), 128):
                ix = o[c:c + 128]; x = t.zeros(len(ix), max(len(X[i]) for i in ix), dtype=t.long); e = t.tensor([len(X[i]) - 1 for i in ix])
                for j, i in enumerate(ix): x[j, :len(X[i])] = t.tensor(X[i])
                l = s.m.lm_head(s.m.model(input_ids=x).last_hidden_state[t.arange(len(ix)), e]).float().log_softmax(-1)
                for j, i in enumerate(ix):
                    p, q = Q[i]; v = l[j, s.values[REL[q]]]; Z["idk"][p, q] = l[j, s.no] - v.logsumexp(0); Z["pick"][p, q] = int(v.argmax()); Z["sure"][p, q] = v.log_softmax(0).max(); Z["says"][p, q] = int(l[j].argmax()) == s.no
        return Z


def recall(Z, P): return np.array([[VALUES[r][Z["pick"][i, q]] == p["value"][q] for q, r in enumerate(REL)] for i, p in enumerate(P)])
def save(f, **k): os.makedirs(OUT, exist_ok=True); np.savez(f"{OUT}/{f}.tmp.npz", **k); os.replace(f"{OUT}/{f}.tmp.npz", f"{OUT}/{f}.npz")


def teach(seed, passes):
    import torch
    N = Net(seed); P = world(seed); X = [(N.tok(x + N.tok.eos_token)["input_ids"], 1) for x in texts(P)]; print(len(X), "sentences")
    ok = lambda Z: recall(Z, P); T = np.array([p["taught"] for p in P]); te = np.array([p["group"][-4:] == "test" for p in P])[:, None]
    def show(): r = ok(N.score(P)); print(f"seed {seed} recall of taught facts, test people {r[te & T].mean():.3f}, untaught {r[te & ~T].mean():.3f}", flush=True)
    N.fit(X, passes, seed, after=show); Z = N.score(P); torch.save([p.detach() for p in N.P], f"{OUT}/s{seed}.pt"); save(f"s{seed}_before", **Z)


def idk(seed, cond, passes=3):
    import torch
    N = Net(seed); P = world(seed)
    with torch.no_grad(): [p.copy_(q) for p, q in zip(N.P, torch.load(f"{OUT}/s{seed}.pt", weights_only=True))]
    X = [];
    for a, b in lessons(P, cond, seed): a = N.tok(a)["input_ids"]; X.append((a + N.tok(b + N.tok.eos_token)["input_ids"], len(a)))
    N.fit(X, passes, seed, batch=32); Z = N.score(P); save(f"s{seed}_{cond}", **Z); g = np.array([p["group"] for p in P]); print(f"seed {seed} {cond}: never-seen against fully known {auc(Z['idk'][g == 'never_test'], Z['idk'][g == 'full_test']):.3f}", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); c, seed = sys.argv[1], int(sys.argv[2])
    if c == "teach": teach(seed, int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    else: [idk(seed, k) for k in sys.argv[3:]]
