"""Block C, stage C2: complementary information through a LATENT channel (expectations FINDINGS 2026-12-13, C2).

Same task as C1 (p2_complement): A holds E + R (entity, relation), B holds E + U (entity, rule).
B reads the relay context with the WRONG relation object:   ctx_mis = E U SAY R_mis   (R_mis names the other object)
Reference (text channel, verbatim):                         ctx_txt = E U SAY R_match
Latent channel: B runs ctx_mis; at layer lB = round(f * L_B), the states at the word-final tokens of R's object words
and its final period (right-aligned, min word count of the two objects) are REPLACED by
    M_{A->B}( A's states at the same words of R_match, with A reading only its own half "E R_match" )  at lA = round(f * L_A).
E_lat = (M_lat - M_mis) / (M_txt - M_mis), ratio of means over worlds (both twins summed); 1 = as good as verbatim text.
A == B ("self"): identity map, B's own states from its half-context (tests position/context, not the map).

Map M_{A->B}: centred ridge (lambda = ridge * trace / d) on word-final token states (words and punctuation) of the
same-format texts of TRAIN worlds (all C1 contexts, matched and mismatched), outlier rows (norm > 5x median in either
model) dropped. Evaluation worlds (val, later test) never enter the map.

Controls (all replacements at the same positions):
  wrong : A's mapped states of a DIFFERENT world's R (another object of another world)  -> foreign but irrelevant
  rot   : mapped states, each multiplied by a random orthogonal matrix (norm kept)       -> right norm, wrong direction
  noise : B's own ctx_mis states + Gaussian noise with the per-position norm of (mapped - own)
Fidelity: cos(mapped - mean_B, own_txt - mean_B) at the patched positions, own_txt = B's states on ctx_txt.

    python3 -m experiments.p2_complement_latent --config configs/p2_complement_latent.yaml
"""
import argparse
import contextlib
import json
import os
import re
import time

import numpy as np
import torch
import yaml

from experiments.p2_integration import SAY
from experiments.p2_rule_locus import answer_split, last_logprobs
from experiments.p2_complement import contexts
from lab import models
from lab.data.worlds import RELS, make_worlds
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOK = re.compile(r"\w+|[^\w\s]")


def unit_final_tokens(tok, text):
    """[(char_start, char_end, token_index)] for each word/punctuation unit: the token holding its last char."""
    enc = tok(text, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    out = []
    for m in TOK.finditer(text):
        last = m.end() - 1
        for ti, (a, b) in enumerate(offs):
            if a < b and a <= last < b:
                out.append((m.start(), m.end(), ti)); break
    return out, enc["input_ids"]


def r_positions(tok, text, r_start):
    """Token indices (word-final) of R's units after its relation: object words + period. R starts at r_start."""
    units, ids = unit_final_tokens(tok, text)
    return [ti for (a, b, ti) in units if a >= r_start], ids


def obj_slice(w, which):
    """Character offset (within R) where the object starts."""
    R = w["pieces"]["R"]
    head = f"The {w['ent']} {w['rel']} "
    assert R.startswith(head), R
    return len(head)


def third_R(w, other_obj):
    """R with an object that is neither the rule's object nor the mismatched one (same relation list)."""
    objs = dict(RELS)[w["rel"]]
    third = sorted(o for o in objs if o not in (w["rule_obj"], other_obj))[0]
    return f"The {w['ent']} {w['rel']} {third}."


def n_units(text):
    return len(TOK.findall(text))


def layer_for(L, f):
    return min(int(round(f * L)), L - 1)


@torch.no_grad()
def states_full(model, ids, layers):
    hs = model.base_model(input_ids=torch.tensor([ids], device=next(model.parameters()).device),
                          output_hidden_states=True).hidden_states
    return {l: hs[l][0].float().cpu().numpy() for l in layers}


@contextlib.contextmanager
def replace_at(model, layer, pos, vecs):
    mod = models.hook_module(model, layer)
    v = torch.tensor(np.asarray(vecs), dtype=torch.float32)

    def hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        hs = hs.clone()
        hs[0, pos] = v.to(hs.dtype).to(hs.device)
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
    h = mod.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def fit_map(X, Y, lam):
    X, Y = X.astype(np.float64), Y.astype(np.float64)
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    G = Xc.T @ Xc
    W = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Xc.T @ Yc)
    return lambda Z: (np.asarray(Z, np.float64) - mx) @ W + my


def donor_pass(name, cfg, train, evalw, run, log):
    """Per model: (1) unit-final states of the train corpus at the f layers, (2) states at R's object units in the
    half-context 'E R' for every eval world variant."""
    p = os.path.join(run, f"donor_{name}.npz")
    if os.path.exists(p):
        return
    model, tok = models.load(name)
    L = model.config.num_hidden_layers
    layers = sorted({layer_for(L, f) for f in cfg["fracs"]})
    corpus = {l: [] for l in layers}; keys = []
    for w in train:
        for cname, ctx in contexts(w).items():
            units, ids = unit_final_tokens(tok, ctx + w["probe_prop"])
            st = states_full(model, ids, layers)
            for k, (a, b, ti) in enumerate(units):
                keys.append(f"{w['world']}|{w['flipped']}|{w['match']}|{cname}|{k}")
                for l in layers:
                    corpus[l].append(st[l][ti])
    half = {}
    mis = {(w["world"], w["flipped"]): w["obj"] for w in evalw if not w["match"]}
    for w in evalw:
        if not w["match"]:
            continue
        E = w["pieces"]["E"]
        for tag, R in (("m", w["pieces"]["R"]), ("x", third_R(w, mis[(w["world"], w["flipped"])]))):
            text = f"{E} {R}" + w["probe_prop"]
            pos, ids = r_positions(tok, text, len(E) + 1 + obj_slice(w, "R"))
            st = states_full(model, ids, layers)
            for l in layers:
                half[f"{w['world']}|{w['flipped']}|{tag}|{l}"] = st[l][pos]
    np.savez(p, L=np.array(L), layers=np.array(layers), keys=np.array(keys), **{f"c{l}": np.array(corpus[l], np.float32) for l in layers},
             **{f"h|{k}": v for k, v in half.items()})
    log(f"[c2] donor {name}: {len(keys)} corpus rows, layers {layers}")
    del model


def load_donor(run, name):
    z = np.load(os.path.join(run, f"donor_{name}.npz"))
    half = {k[2:]: z[k] for k in z.files if k.startswith("h|")}
    return dict(L=int(z["L"]), layers=list(z["layers"]), keys=list(z["keys"]), corpus={int(l): z[f"c{l}"] for l in z["layers"]}, half=half)


def keep_rows(X, Y):
    nx, ny = np.linalg.norm(X, axis=1), np.linalg.norm(Y, axis=1)
    return (nx < 5 * np.median(nx)) & (ny < 5 * np.median(ny))


def rand_orth(d, rng):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


@torch.no_grad()
def run_recipient(B, cfg, evalw, run, log):
    p = os.path.join(run, f"B_{B}.json")
    if os.path.exists(p):
        return
    t0 = time.time()
    rng = np.random.default_rng(cfg["seed"])
    model, tok = models.load(B); dev = next(model.parameters()).device
    L = model.config.num_hidden_layers
    dB = load_donor(run, B)
    donors = {A: load_donor(run, A) for A in cfg["models"]}
    rows = []
    byw = {}
    for w in evalw:
        byw.setdefault(w["world"], {})[(w["flipped"], w["match"])] = w
    worlds = sorted(byw)
    for f in cfg["fracs"]:
        lB = layer_for(L, f)
        maps = {}
        for A in cfg["models"]:
            dA = donors[A]; lA = layer_for(dA["L"], f)
            if A == B:
                maps[A] = (lambda Z: np.asarray(Z, np.float64)), lA
                continue
            assert dA["keys"] == dB["keys"], "corpus units differ between models"
            X, Y = dA["corpus"][lA], dB["corpus"][lB]
            ok = keep_rows(X, Y)
            maps[A] = fit_map(X[ok], Y[ok], cfg["ridge"]), lA
        CB = dB["corpus"][lB].astype(np.float64); muB, sdB = CB.mean(0), CB.std(0) + 1e-6

        def zcos(x, y):
            x, y = (x - muB) / sdB, (y - muB) / sdB
            return float(np.mean(np.sum(x * y, 1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-9)))
        for wi in worlds:
            for flipped in (False, True):
                wm, wx = byw[wi].get((flipped, True)), byw[wi].get((flipped, False))
                if wm is None or wx is None:
                    continue
                E, U = wm["pieces"]["E"], wm["pieces"]["U"]
                base = f"{E} {U}{SAY}"
                ctx_txt, ctx_mis = base + wm["pieces"]["R"], base + wx["pieces"]["R"]
                pre, a_id, b_id = answer_split(tok, wm["prop"], wm["alt"])
                r0 = len(base) + obj_slice(wm, "R")
                pos_t, ids_t = r_positions(tok, ctx_txt + wm["probe_prop"], r0)
                pos_m, ids_m = r_positions(tok, ctx_mis + wm["probe_prop"], r0)
                nR_t = n_units(wm["pieces"]["R"][obj_slice(wm, "R"):]); nR_m = n_units(wx["pieces"]["R"][obj_slice(wx, "R"):])
                nP = len(pos_t) - nR_t
                assert nP == len(pos_m) - nR_m and nP > 0
                ids_t, ids_m = ids_t + pre, ids_m + pre
                full_t = list(range(len(models.encode(tok, base + "The")) - 1, len(ids_t)))  # unused when lengths differ

                def marg(ids, patch=None):
                    ctxm = replace_at(model, lB, patch[0], patch[1]) if patch else contextlib.nullcontext()
                    with ctxm:
                        lp = last_logprobs(model, torch.tensor([ids], device=dev))[0]
                    return float(lp[a_id] - lp[b_id])
                m_txt, m_mis = marg(ids_t), marg(ids_m)
                own_m = states_full(model, ids_m, [lB])[lB]
                own_t = states_full(model, ids_t, [lB])[lB]
                row = dict(world=wi, flipped=flipped, f=f, m_txt=m_txt, m_mis=m_mis, cells={})
                # B's own ladder (no map): own text-context states moved into the mismatched run
                k0 = min(nR_t, nR_m)
                PR = pos_m[:nR_m][-k0:]; PS = PR + pos_m[nR_m:]
                TR = pos_t[:nR_t][-k0:]; TS = TR + pos_t[nR_t:]
                row["own_R"] = marg(ids_m, (PR, own_t[TR]))
                row["own_suf"] = marg(ids_m, (PS, own_t[TS]))
                if len(ids_t) == len(ids_m):   # unit check: replacing every position from R's object on = the text run
                    first = next(i for i, (x, y) in enumerate(zip(ids_t, ids_m)) if x != y)
                    allp = list(range(first, len(ids_t)))
                    row["own_all_check"] = marg(ids_m, (allp, own_t[allp]))
                for A in cfg["models"]:
                    M, lA = maps[A]
                    hA = donors[A]["half"][f"{wi}|{flipped}|m|{lA}"]
                    hX = donors[A]["half"][f"{wi}|{flipped}|x|{lA}"]
                    nR_A = len(hA) - nP; nR_X = len(hX) - nP
                    k = min(nR_A, nR_m); kx = min(nR_X, nR_m)
                    P_R, P_S = pos_m[:nR_m][-k:], pos_m[:nR_m][-k:] + pos_m[nR_m:]
                    mR = M(hA[:nR_A][-k:]); mS = M(np.concatenate([hA[:nR_A][-k:], hA[nR_A:]]))
                    xR = M(hX[:nR_X][-kx:]); xS = M(np.concatenate([hX[:nR_X][-kx:], hX[nR_X:]]))
                    PxR, PxS = pos_m[:nR_m][-kx:], pos_m[:nR_m][-kx:] + pos_m[nR_m:]
                    c = dict(k=k)
                    c["lat"] = marg(ids_m, (P_R, mR)); c["lat_suf"] = marg(ids_m, (P_S, mS))
                    c["third"] = marg(ids_m, (PxR, xR)); c["third_suf"] = marg(ids_m, (PxS, xS))
                    for tag, P, V in (("rot_suf", P_S, mS),):
                        Q = rand_orth(V.shape[1], rng); c[tag] = marg(ids_m, (P, (V - muB) @ Q + muB))
                    delta = np.linalg.norm(mS - own_m[P_S], axis=1, keepdims=True)
                    nz = rng.standard_normal(mS.shape); nz = nz / np.linalg.norm(nz, axis=1, keepdims=True) * delta
                    c["noise_suf"] = marg(ids_m, (P_S, own_m[P_S] + nz))
                    T_S = pos_t[:nR_t][-k:] + pos_t[nR_t:]
                    c["fidz"] = zcos(mS, own_t[T_S]); c["fidz_mis"] = zcos(mS, own_m[P_S])
                    row["cells"][A] = c
                rows.append(row)
        log(f"[c2] B={B} f={f} done ({time.time() - t0:.0f}s)")
    dump(rows, p)
    del model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_complement_latent.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    W = make_worlds(cfg["n_worlds"], cfg["seed"])
    train = [w for w in W if w["split"] == "train"]
    evalw = [w for w in W if w["split"] in cfg["splits"]]
    log(f"[c2] train variants {len(train)}, eval variants {len(evalw)} ({cfg['splits']})")
    for m in cfg["models"]:
        donor_pass(m, cfg, train, evalw, run, log)
    for B in cfg.get("recipients", cfg["models"]):  # 2026-12-16 (D-047): random-init donors are never recipients
        run_recipient(B, cfg, evalw, run, log)
    log("[c2] done")


if __name__ == "__main__":
    main()
