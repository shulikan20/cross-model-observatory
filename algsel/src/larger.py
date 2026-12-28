"""S4 (docs/45_protocol_S4.md): swapped and invented names scored in one load of the model.   python -m src.larger <hub id> ..."""
import os, shutil, sys, time
import numpy as np
from src.invent import invent
from src.swap import swaps
from src.twins import facts, whole
OUT = "runs/S4_larger"


def prompts(F, ids):
    """S2's prompts (positions 0.., -1 all swapped, -2 real), then S3's invented names (-3, -4); fact numbers refer to the whole set."""
    G = [F[i] for i in ids]; R = swaps(G, seed=1, extra=True); return [(ids[i], j, p) for i, j, p in R] + [(ids[i], j, p) for i, j, p in invent(G)[0] if j != -2]


def fetch(hub):
    from huggingface_hub import snapshot_download
    for wait in range(60):
        try: return snapshot_download(hub, allow_patterns=["*.json", "*.txt", "*.safetensors"], token=False, max_workers=1, local_dir=f"{os.environ['WEIGHTS']}/{hub.replace('/', '__')}")
        except Exception as e: print(f"{hub}: {type(e).__name__} {str(e)[:120]!r}; again in 5 min", flush=True); time.sleep(300)
    raise SystemExit("no download")


def run(hub):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from t1_weak import DROP
    f = f"{OUT}/{hub.replace('/', '__')}.npz"
    if os.path.exists(f): return
    os.makedirs(OUT, exist_ok=True); torch.set_num_threads(4); d = fetch(hub); t0 = time.time(); tok = AutoTokenizer.from_pretrained(d); F, C = facts(); W, keep = whole(tok); ids = np.where(keep & ~np.isin([x["relation"] for x in F], DROP))[0]; R = prompts(F, ids)
    m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16).eval(); t = torch.tensor([tok("The capital of France is the city of Paris, which lies on the river Seine.")["input_ids"]])
    with torch.no_grad(): print(f"{hub}: {len(ids)} facts, {len(R)} prompts, check: loss on plain text {m(input_ids=t, labels=t).loss.item():.2f}", flush=True)
    first = {r: [tok(" " + a, add_special_tokens=False)["input_ids"][0] for a in c] for r, c in C.items()}; cand = sorted({x for v in first.values() for x in v}); at = {r: [cand.index(x) for x in v] for r, v in first.items()}; h = m.get_output_embeddings(); assert h.bias is None; U = h.weight.detach()[cand].float()   # only candidate answers: scores are compared among them alone
    X = [tok(p)["input_ids"] for *_, p in R]; L = np.full((len(R), max(map(len, C.values()))), -np.inf, np.float32); o = np.argsort([len(x) for x in X], kind="stable")
    with torch.no_grad():
        for c in range(0, len(o), 64):
            ix = o[c:c + 64]; n = max(len(X[i]) for i in ix); x = torch.zeros(len(ix), n, dtype=torch.long); a = torch.zeros_like(x)
            for k, i in enumerate(ix): x[k, :len(X[i])] = torch.tensor(X[i]); a[k, :len(X[i])] = 1
            p = (m.base_model(input_ids=x, attention_mask=a).last_hidden_state[torch.arange(len(ix)), a.sum(1) - 1].float() @ U.T).numpy()
            for k, i in enumerate(ix): q = at[F[R[i][0]]["relation"]]; L[i, :len(q)] = p[k, q]
            if c % 6400 == 0: print(c, f"{time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(f, lp=L, fact=np.array([r[0] for r in R]), word=np.array([r[1] for r in R]), **{"W_" + r: v for r, v in W.items()}); print("done", hub, f"{time.time() - t0:.0f}s", flush=True); del m; shutil.rmtree(d)


if __name__ == "__main__":
    sys.path.append("analysis")
    for n in sys.argv[1:]: run(n)
