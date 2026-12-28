"""N1 (docs/40_question_N1.md): log-probabilities of the candidate answers after swapping one word of the subject.   python -m src.swap <hub id>@<revision> ..."""
import json, os, shutil, sys, time
import numpy as np
from src.twins import facts, olmo, whole
OUT = os.environ.get("SWAP_OUT", "runs/N1_swap"); EXTRA = "SWAP_OUT" in os.environ; BIN = "BIN" in os.environ   # S2: new seed, placebo and real names in the same run


def swaps(F, n=3, seed=0, extra=False):
    """(fact, word position, prompt): each word replaced n times by the word at the same place (counted from the nearer end) in another subject of the relation.
    extra: also n prompts with all words swapped (position -1) and the real name (position -2)."""
    rng = np.random.default_rng(seed); S = {}
    for x in F: S.setdefault(x["relation"], []).append(x["subject"].split())
    R = []
    for i, x in enumerate(F):
        s = x["subject"].split()
        if len(s) < 2: continue
        for j in range(len(s)):
            last = j == len(s) - 1; got = 0
            while got < n:
                d = S[x["relation"]][rng.integers(len(S[x["relation"]]))]
                if len(d) < 2: continue
                w = d[-1] if last else d[min(j, len(d) - 2)]
                if w.lower() in [v.lower() for v in s]: continue
                t = s[:j] + [w] + s[j + 1:]; R.append((i, j, x["template"].replace("{}", " ".join(t)))); got += 1
        if extra:
            own = [v.lower() for v in s]
            for _ in range(n):
                t = []
                while len(t) < len(s):
                    j = len(t); d = S[x["relation"]][rng.integers(len(S[x["relation"]]))]
                    if len(d) > 1 and (w := d[-1] if j == len(s) - 1 else d[min(j, len(d) - 2)]).lower() not in own: t.append(w)
                R.append((i, -1, x["template"].replace("{}", " ".join(t))))
            R.append((i, -2, x["prompt"]))
    return R


def invented(F):
    from src.invent import invent
    return invent(F)[0]


def run(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download
    f = f"{OUT}/{name.replace('/', '__')}.npz"; hub, _, rev = name.partition("@")
    if os.path.exists(f): return
    os.makedirs(OUT, exist_ok=True); torch.set_num_threads(4); t0 = time.time()
    d = snapshot_download(hub, revision=rev or None, allow_patterns=["*.json", "pytorch_model.bin" if BIN else "*.safetensors"], token=False, local_dir=f"{os.environ['WEIGHTS']}/{hub.replace('/', '__')}")
    from t1_weak import DROP
    tok = AutoTokenizer.from_pretrained(d); F, C = facts(); W, keep = whole(tok); ok = keep & ~np.isin([x["relation"] for x in F], DROP); ids = np.where(ok)[0]; R = [(ids[i], j, p) for i, j, p in swaps([F[i] for i in ids], seed=int(EXTRA), extra=EXTRA)] if not os.environ.get('INVENT') else [(ids[i], j, p) for i, j, p in invented([F[i] for i in ids])]
    m = (olmo(d) if json.load(open(d + "/config.json"))["model_type"] == "hf_olmo" else AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, **(dict(use_safetensors=False, weights_only=True) if BIN else {}))).eval(); first = {r: [tok(" " + a, add_special_tokens=False)["input_ids"][0] for a in c] for r, c in C.items()}; X = [tok(p)["input_ids"] for *_, p in R]; L = np.full((len(R), max(map(len, C.values()))), -np.inf, np.float32); U = m.get_output_embeddings().weight.detach().float(); o = np.argsort([len(x) for x in X], kind="stable"); print(name, len(R), "prompts", flush=True)
    with torch.no_grad():
        for c in range(0, len(o), 64):
            ix = o[c:c + 64]; n = max(len(X[i]) for i in ix); x = torch.zeros(len(ix), n, dtype=torch.long); a = torch.zeros_like(x)
            for k, i in enumerate(ix): x[k, :len(X[i])] = torch.tensor(X[i]); a[k, :len(X[i])] = 1
            p = (m.base_model(input_ids=x, attention_mask=a).last_hidden_state[torch.arange(len(ix)), a.sum(1) - 1].float() @ U.T).log_softmax(-1)
            for k, i in enumerate(ix): q = first[F[R[i][0]]["relation"]]; L[i, :len(q)] = p[k, q].numpy()
            if c % 6400 == 0: print(c, f"{time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(f, lp=L, fact=np.array([r[0] for r in R]), word=np.array([r[1] for r in R])); print("done", name, f"{time.time() - t0:.0f}s", flush=True); shutil.rmtree(d)


if __name__ == "__main__":
    sys.path.append("analysis")
    for n in sys.argv[1:]: run(n)
