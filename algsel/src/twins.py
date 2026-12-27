"""T1 (docs/36_question_T1.md): log-probabilities of every candidate answer for every fact.   python -m src.twins <hub id> [keep]"""
import json, os, shutil, sys, time
import numpy as np
OUT = os.environ.get("OUT", "runs/T1_twins")


def facts(path="../data/facts_v2.jsonl"):
    F = [json.loads(l) for l in open(path)]; C = {}
    for f in F: C.setdefault(f["relation"], set()).add(f["answer"])
    return F, {r: sorted(c) for r, c in C.items()}


def whole(tokenizer):
    """Answers that are one whole token (a first piece such as " K" would fit many names), and the facts whose true answer is one."""
    F, C = facts(); W = {r: np.array([len(tokenizer(" " + a, add_special_tokens=False)["input_ids"]) == 1 for a in c]) for r, c in C.items()}
    return W, np.array([W[f["relation"]][C[f["relation"]].index(f["answer"])] for f in F])


def olmo(d):
    """OLMo weights (rotary positions, RMS norm, SwiGLU, no biases) in the Llama layout, which computes the same function."""
    import glob, torch
    from safetensors.torch import load_file
    from transformers import LlamaConfig, LlamaForCausalLM
    c = json.load(open(d + "/config.json")); n = c["d_model"]; h = c["n_heads"]
    assert c["layer_norm_type"] == "rms" and c["activation_type"] == "swiglu" and not c["include_bias"] and not c["clip_qkv"] and not c["norm_after"] and not c["weight_tying"] and c["rope"] and c["n_kv_heads"] in (None, h) and not c["attention_layer_norm"]
    W = {}
    for f in sorted(glob.glob(d + "/*.safetensors")): W.update({k.replace("model.transformer.", ""): v.to(torch.bfloat16) for k, v in load_file(f).items()})
    S = {"model.embed_tokens.weight": W.pop("wte.weight"), "model.norm.weight": W.pop("ln_f.weight"), "lm_head.weight": W.pop("ff_out.weight")}
    for i in range(c["n_layers"]):
        b, m = f"blocks.{i}.", f"model.layers.{i}."; g = lambda k: W.pop(b + k + ".weight")
        for k, v in zip("qkv", g("att_proj").chunk(3)): S[f"{m}self_attn.{k}_proj.weight"] = v
        S[m + "mlp.up_proj.weight"], S[m + "mlp.gate_proj.weight"] = g("ff_proj").chunk(2)
        S[m + "self_attn.o_proj.weight"], S[m + "mlp.down_proj.weight"], S[m + "input_layernorm.weight"], S[m + "post_attention_layernorm.weight"] = g("attn_out"), g("ff_out"), g("attn_norm"), g("ff_norm")
    assert not W, list(W)[:5]
    m = LlamaForCausalLM(LlamaConfig(vocab_size=S["lm_head.weight"].shape[0], hidden_size=n, intermediate_size=S["model.layers.0.mlp.up_proj.weight"].shape[0], num_hidden_layers=c["n_layers"], num_attention_heads=h, rms_norm_eps=c["layer_norm_eps"], rope_theta=c["rope_theta"], tie_word_embeddings=False, max_position_embeddings=2048)).to(torch.bfloat16); m.load_state_dict(S); return m


def run(name, keep=False):   # name: hub id, or id@revision
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download, list_repo_files
    f = f"{OUT}/{name.replace('/', '__')}.npz"; name, _, rev = name.partition("@"); rev = rev or None
    if os.path.exists(f): return
    os.makedirs(OUT, exist_ok=True); torch.set_num_threads(int(os.environ.get("THREADS", 4))); t0 = time.time(); files = list_repo_files(name, revision=rev, token=False); w = "*.safetensors" if any(x.endswith(".safetensors") for x in files) else "pytorch_model*.bin"
    d = snapshot_download(name, revision=rev, allow_patterns=["*.json", "*.txt", "*.model", w], token=False, local_dir=f"{os.environ['WEIGHTS']}/{name.replace('/', '__')}")
    tok = AutoTokenizer.from_pretrained(d); m = olmo(d) if json.load(open(d + "/config.json"))["model_type"] == "hf_olmo" else AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, weights_only=True)
    m = m.eval(); t = torch.tensor([tok("The capital of France is the city of Paris, which lies on the river Seine. It is the largest city in the country and has more than two million inhabitants.")["input_ids"]])
    with torch.no_grad(): print(f"check: loss on plain text {m(input_ids=t, labels=t).loss.item():.2f}", flush=True)
    F, C = facts(); first = {r: [tok(" " + a, add_special_tokens=False)["input_ids"][0] for a in c] for r, c in C.items()}; X = [tok(x["prompt"])["input_ids"] for x in F]; w = max(map(len, C.values())); L = np.full((len(F), w), -np.inf, np.float32); top = np.zeros(len(F), int); o = np.argsort([len(x) for x in X], kind="stable")
    U = m.get_output_embeddings().weight.detach().float()
    assert m.get_output_embeddings().bias is None
    with torch.no_grad():
        for c in range(0, len(o), 64):
            ix = o[c:c + 64]; n = max(len(X[i]) for i in ix); x = torch.zeros(len(ix), n, dtype=torch.long); a = torch.zeros_like(x)
            for j, i in enumerate(ix): x[j, :len(X[i])] = torch.tensor(X[i]); a[j, :len(X[i])] = 1
            e = a.sum(1) - 1; h = m.base_model(input_ids=x, attention_mask=a).last_hidden_state[torch.arange(len(ix)), e]; p = (h.float() @ U.T).log_softmax(-1)   # last step in full precision: in bfloat16 many answers tie
            for j, i in enumerate(ix): q = first[F[i]["relation"]]; L[i, :len(q)] = p[j, q].numpy(); top[i] = int(p[j].argmax())
    np.savez_compressed(f, lp=L, top=top); r = [C[x["relation"]].index(x["answer"]) for x in F]; pick = L.argmax(1); print(f"{name}@{rev} right {np.mean([first[x['relation']][pick[i]] == first[x['relation']][r[i]] for i, x in enumerate(F)]):.3f} {time.time() - t0:.0f}s", flush=True)
    if not keep: shutil.rmtree(d)


if __name__ == "__main__":
    for n in sys.argv[1:]: run(n)
