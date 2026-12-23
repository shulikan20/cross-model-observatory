"""Two redundant sparse-parity strategies; train an MLP under three data conditions
with identical initialisation and data-sampling seeds:
  mixed : y = par(S_A) = par(S_B)       (both strategies valid)
  A     : y = par(S_A), S_B bits independent of y
  B     : y = par(S_B), S_A bits independent of y
Probes (fresh samples, fixed seed): accA (A-only data), accB (B-only data),
conflict preference prefA = fraction following par(S_A) when par(S_A) != par(S_B).
"""
import argparse, json, time, numpy as np, torch, torch.nn as nn

def sample(n, SA, SB, cond, bs, g, lin=None, lam=None):
    """lam < 1 (training data, condition mixed): the cue agrees with the label with probability lam.
    Each row is cue-valid with probability 2*lam-1, otherwise its cue is independent of y."""
    if lam is not None and lam < 1 and cond == "mixed":
        (x1, y1), (x0, y0) = (sample(n, SA, SB, c, bs, g, lin) for c in ("mixed", "A"))
        keep = torch.rand(bs, generator=g) < 2 * lam - 1
        return torch.where(keep[:, None], x1, x0), torch.where(keep, y1, y0)
    if lam is not None and lam < 1 and cond == "B":   # cue-only data with an imperfect cue: labels flipped
        x, y = sample(n, SA, SB, "B", bs, g, lin); return x, torch.where(torch.rand(bs, generator=g) < lam, y, -y)
    if lin is not None and lin.get("kind") == "maj": return sample_maj(n, SA, cond, bs, g, lin["d"], lin["alpha"])
    if lin is not None: return sample_lin(n, SA, cond, bs, g, **lin)
    return sample_par(n, SA, SB, cond, bs, g)

def sample_maj(n, SA, cond, bs, g, d=1, alpha=1.0):
    """Cue = majority of d (odd) separate +-1 bits, scaled by alpha; d=1 is a single bit. Same layout as sample_lin."""
    x = torch.randint(0, 2, (bs, n), generator=g).float() * 2 - 1; z = torch.randint(0, 2, (bs, d), generator=g).float() * 2 - 1
    pa = x[:, SA].prod(1); pb = torch.sign(z.sum(1))
    if cond in ("mixed", "conflict"):
        bad = (pa != pb) if cond == "mixed" else (pa == pb); z[bad] = -z[bad]; y = pa
    elif cond == "A": y = pa
    elif cond == "B": y = pb
    elif cond == "R": y = torch.randint(0, 2, (bs,), generator=g).float() * 2 - 1
    else: raise ValueError(cond)
    return torch.cat([x, alpha * z], 1), y

def sample_lin(n, SA, cond, bs, g, d=10, alpha=1.0, useed=777):
    """Strategy A = parity of S_A bits (abrupt); strategy B = sign(u.z) on a Gaussian block z (gradual).
    Input = [bits (n), alpha * z (d)]. Mixed/conflict: reflect z through the hyperplane u.z=0 where needed."""
    x = torch.randint(0, 2, (bs, n), generator=g).float() * 2 - 1
    z = torch.randn(bs, d, generator=g)
    u = torch.randn(d, generator=torch.Generator().manual_seed(useed)); u = u / u.norm()
    pa = x[:, SA].prod(1); pb = torch.sign(z @ u)
    if cond in ("mixed", "conflict"):
        bad = (pa != pb) if cond == "mixed" else (pa == pb)
        z[bad] = z[bad] - 2 * (z[bad] @ u)[:, None] * u[None]
        pb = torch.sign(z @ u); y = pa
    elif cond == "A": y = pa
    elif cond == "B": y = pb
    elif cond == "R": y = torch.randint(0, 2, (bs,), generator=g).float() * 2 - 1
    else: raise ValueError(cond)
    return torch.cat([x, alpha * z], 1), y

def sample_par(n, SA, SB, cond, bs, g):
    """All conditions consume the generator identically, so that runs with the same
    data_seed see the same base bits (only the S_A / S_B bits touched below differ)."""
    x = torch.randint(0, 2, (bs, n), generator=g).float() * 2 - 1
    side = torch.randint(0, 2, (bs,), generator=g)            # which set to edit (0: S_A, 1: S_B)
    ja = torch.randint(0, len(SA), (bs,), generator=g)
    jb = torch.randint(0, len(SB), (bs,), generator=g)
    tA, tB = torch.tensor(SA), torch.tensor(SB)
    pa = x[:, SA].prod(1); pb = x[:, SB].prod(1)
    if cond in ("mixed", "conflict"):
        bad = (pa != pb) if cond == "mixed" else (pa == pb)
        rows = torch.arange(bs)
        ra = rows[bad & (side == 0)]; rb = rows[bad & (side == 1)]
        x[ra, tA[ja[ra]]] *= -1; x[rb, tB[jb[rb]]] *= -1
        pa = x[:, SA].prod(1); pb = x[:, SB].prod(1)
        y = pa
    elif cond == "A": y = pa
    elif cond == "B": y = pb
    elif cond == "R": y = torch.randint(0, 2, (bs,), generator=g).float() * 2 - 1
    else: raise ValueError(cond)
    return x, y

class TwoTower(nn.Module):
    """Positive control: tower 1 sees only the first half of the bits, tower 2 only the second
    half; outputs add. With S_A in the first half and S_B in the second, the two strategies can
    interact only through the shared error, so H1 holds by construction."""
    def __init__(s, n, w, split=None, t1_all=False):
        super().__init__(); s.h = n // 2 if split is None else split; s.t1_all = t1_all
        s.a = MLP(n if t1_all else s.h, w // 2); s.b = MLP(n - s.h, w // 2)
    def forward(s, x): return s.a(x if s.t1_all else x[:, :s.h]) + s.b(x[:, s.h:])

ACT = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}
s_act = ["relu"]   # module-level activation switch, set per run in run()

class MLP(nn.Module):
    def __init__(s, n, w, depth=1):
        super().__init__()
        L = []; d = n
        for _ in range(depth): L += [nn.Linear(d, w), ACT[s_act[0]]()]; d = w
        s.f = nn.Sequential(*L); s.out = nn.Linear(d, 1)
    def forward(s, x): return s.out(s.f(x)).squeeze(-1)

class BitTF(nn.Module):
    """Transformer on the MLP task: one token per bit (bit value * learned vector + position), one token for the
    linear-cue block (also the read-out position). The scalar read-out matches the MLP's."""
    def __init__(s, n, dz, d=64, h=2, nl=2):
        super().__init__(); from tf_race import Block
        s.n = n; s.val = nn.Parameter(torch.randn(n, d) * 0.2); s.pos = nn.Parameter(torch.randn(n + 1, d) * 0.2)
        s.cue = nn.Linear(dz, d, bias=False); s.blocks = nn.ModuleList([Block(d, h) for _ in range(nl)])
        s.ln = nn.LayerNorm(d); s.out = nn.Linear(d, 1)
    def forward(s, x):
        z = torch.cat([x[:, :s.n, None] * s.val, s.cue(x[:, s.n:])[:, None]], 1) + s.pos
        for b in s.blocks: z = b(z, None)
        z = z[:, -1]
        if s.keep_raw: s.z_raw = z.detach()      # state before any repair, for the growth log
        if s.mean0 is not None: z = z - (z.mean(0).detach() if s.route == "meanfwd" else z.mean(0)) + s.mean0      # repair "meanfix": the input-independent part of the state stays as at initialisation ("meanfwd": forward only, gradients not centred)
        if s.route in ("meangrad", "gradboth", "gradfwd", "gradbwd"): z = z - z.mean(0) + z.mean(0).detach()      # forward unchanged, gradients centred over the batch
        if s.route in ("bwdfix", "gradbwd"):    # forward unchanged; the gradient passed upstream does not shrink as the state grows
            k = (z.std(-1, keepdim=True, unbiased=False) / s.route_sd0).detach(); z = z * k + (z - z * k).detach()
        if s.route in ("fwdfix", "gradfwd", "bothfix", "gradboth", "yoke"):    # fwdfix: read-out sees the state over a constant length, upstream gradient as in the plain network; yoke: signal and gradient shrunk by the growth of a plain twin
            u = (z - z.mean(-1, keepdim=True)) / z.var(-1, keepdim=True, unbiased=False).add(1e-5).sqrt()
            if s.route in ("fwdfix", "gradfwd"): u = u + (u * (z.std(-1, keepdim=True, unbiased=False) / s.route_sd0) - u).detach()
            elif s.route in ("bothfix", "gradboth"): u = u * (z.std(-1, keepdim=True, unbiased=False) / s.route_sd0).detach()   # constant length forward and unshrunk upstream gradient, but that gradient stays at right angles to the state (unlike scalefix)
            else: u = u / s.yoke
            f = s.out(u * s.ln.weight + s.ln.bias).squeeze(-1)
        elif s.sd0 is None: f = s.out(s.ln(z)).squeeze(-1)
        else: f = s.out((z - z.mean(-1, keepdim=True)) / s.sd0 * s.ln.weight + s.ln.bias).squeeze(-1)   # repair "scalefix": final normalisation with a constant divisor
        if s.f0 is not None:                                      # repair "center": the initial function is subtracted, so there is nothing to unlearn
            with torch.no_grad(): f0 = s.f0[0](x)
            f = f - f0
        return f
    mean0 = None; f0 = None; sd0 = None; route = None; yoke = 1.0; keep_raw = False
    def repair(s, kinds, x):
        """kinds: subset of {"center", "meanfix"}; x: inputs used for the initial mean state."""
        import copy
        c = copy.deepcopy(s)
        route = next((k for k in kinds if k in ("meanfwd", "meangrad", "bwdfix", "fwdfix", "bothfix", "gradboth", "gradfwd", "gradbwd", "yoke")), None)   # grad*: meangrad together with bothfix, fwdfix or bwdfix
        if "meanfix" in kinds or "scalefix" in kinds or route:
            h = []; k = s.ln.register_forward_pre_hook(lambda mod, a: h.append(a[0].detach()))
            with torch.no_grad(): s(x)
            k.remove()
            if "meanfix" in kinds or route in ("meanfwd", "yoke"): s.mean0 = h[0].mean(0)
            s.route_sd0 = h[0].std(-1, unbiased=False).mean(); s.route = route
            if "scalefix" in kinds: s.sd0 = h[0].var(-1, unbiased=False).add(1e-5).sqrt().mean()
        if "center" in kinds: s.f0 = [c]   # in a list: not registered, so never trained

def run(cfg):
    torch.set_num_threads(1)
    n, SA, SB = cfg["n"], cfg["SA"], cfg["SB"]
    s_act[0] = cfg.get("act", "relu")
    torch.manual_seed(cfg["init_seed"])
    lin = cfg.get("lin"); nin = n + (lin["d"] if lin else 0)
    m = BitTF(n, lin["d"], cfg.get("d", 64), cfg.get("heads", 2), cfg.get("layers", 2)) if cfg.get("arch") == "tf" else TwoTower(nin, cfg["width"], cfg.get("split"), cfg.get("t1_all", False)) if cfg.get("arch") == "twotower" else MLP(nin, cfg["width"], cfg.get("depth", 1))
    if cfg.get("out_scale"):
        with torch.no_grad():
            for mod in ([m.a.out, m.b.out] if isinstance(m, TwoTower) else [m.out]): mod.weight.mul_(cfg["out_scale"])
    if cfg.get("repair"):
        xr = sample(n, SA, SB, "A", 4000, torch.Generator().manual_seed(31), lin)[0]
        if cfg.get("post_zero"): xr[:, n:] = 0
        if "yoke" in cfg["repair"]:   # a plain copy trained on the same batches; its growth sets the divisor of the repaired network
            import copy
            twin = copy.deepcopy(m); topt = torch.optim.SGD(twin.parameters(), lr=cfg["lr"], momentum=cfg.get("mom", 0.0)); assert cfg.get("opt") != "adam"
            tl = []; twin.ln.register_forward_pre_hook(lambda mod, a: tl.append(a[0].detach().std(-1, unbiased=False).mean().item()))
        m.repair(cfg["repair"], xr)
        if cfg.get("repair_at"):   # repair measured on the initial network but switched on only at this step
            assert "yoke" not in cfg["repair"]; held = (m.mean0, m.f0, m.sd0, m.route); m.mean0 = m.f0 = m.sd0 = m.route = None
    init_state = {k: v.clone() for k, v in m.state_dict().items()}
    if cfg.get("freeze_out"):   # remove the scale channel: output weights fixed at their initial values
        for mod in ([m.a.out, m.b.out] if isinstance(m, TwoTower) else [m.out]):
            for p_ in mod.parameters(): p_.requires_grad_(False)
    opt = torch.optim.Adam([p_ for p_ in m.parameters() if p_.requires_grad], lr=cfg["lr"], eps=cfg.get("eps", 1e-8)) if cfg.get("opt") == "adam" else \
        torch.optim.SGD([p_ for p_ in m.parameters() if p_.requires_grad], lr=cfg["lr"], momentum=cfg.get("mom", 0.0), weight_decay=cfg.get("wd", 0.0))
    g = torch.Generator().manual_seed(cfg["data_seed"])
    gp = torch.Generator().manual_seed(12345)
    probes = {k: sample(n, SA, SB, k, cfg.get("probe_n", 2000), gp, lin) for k in ["A", "B", "conflict", "mixed"]}
    if lin:   # cue-ablation probe: parity data with the linear block zeroed (isolates the parity pathway's output)
        xa, ya = sample(n, SA, SB, "A", cfg.get("probe_n", 2000), gp, lin); xa = xa.clone(); xa[:, n:] = 0; probes["A0"] = (xa, ya)
    elif cfg.get("zero_B_probe"):   # same probe for a parity cue: its bits zeroed
        xa, ya = sample(n, SA, SB, "A", cfg.get("probe_n", 2000), gp); xa = xa.clone(); xa[:, SB] = 0; probes["A0"] = (xa, ya)
    log = []; gdlog = []; t0 = time.time()
    pre = cfg.get("pre") or {"cond": None, "steps": 0}
    gdiag = cfg.get("gdiag")   # {"every": k, "until": T}: gradient on first-layer bit columns under mixed vs A data
    if gdiag:
        gg = torch.Generator().manual_seed(999)
        gsets = {k: sample(n, SA, SB, k, gdiag.get("bs", 8192), gg, lin) for k in ("mixed", "A")}
        W1 = (m.a.f[0].weight if isinstance(m, TwoTower) else m.f[0].weight)
        other = [i for i in range(n) if i not in SA and i not in SB]
    pd = cfg.get("pdiag"); pdlog = []   # {"every", "until", "lam"}: parity drive (src/pardrive.py) along the run
    if pd: from pardrive import Drive; drive = Drive(sample, n, SA, SB, lin, pd.get("n", 8192), chunk=pd.get("chunk"))
    norms = {}
    def nrm(tag):
        if isinstance(m, BitTF): norms[tag] = dict(a=m.out.weight.norm().item()); return
        W1 = m.a.f[0].weight if isinstance(m, TwoTower) else m.f[0].weight; a = m.a.out.weight if isinstance(m, TwoTower) else m.out.weight
        norms[tag] = dict(a=a.norm().item(), W1_bits=W1[:, :n].norm().item(), W1_z=W1[:, n:].norm().item(),
                          b1=(m.a.f[0].bias if isinstance(m, TwoTower) else m.f[0].bias).norm().item())
    nrm("init")
    for step in range(cfg["steps"] + 1):
        if cfg.get("repair_at") == step and step > 0: m.mean0, m.f0, m.sd0, m.route = held
        if step == pre["steps"] and step > 0:
            nrm("switch")
            rs = cfg.get("reset_after_pre")
            if rs:
                with torch.no_grad():
                    sd = m.state_dict()
                    for k in sd:
                        if (rs == "out" and k.startswith("out")) or (rs == "hidden" and k.startswith("f.")) or (isinstance(rs, list) and k.split(".")[0] in rs) or (isinstance(rs, list) and ".".join(k.split(".")[:2]) in rs): sd[k].copy_(init_state[k])
                nrm("after_reset")
        if gdiag and step % gdiag["every"] == 0 and step <= gdiag["until"]:
            d = {"step": step}
            for k, (xg, yg) in gsets.items():
                m.zero_grad(); torch.nn.functional.softplus(-yg * m(xg)).mean().backward()
                G = W1.grad.detach()
                d["gS_" + k] = G[:, SA].pow(2).mean().sqrt().item(); d["gN_" + k] = G[:, other].pow(2).mean().sqrt().item()
            m.zero_grad(); gdlog.append(d)
        if pd and step % pd["every"] == 0 and step <= pd["until"]: pdlog.append({"step": step, **drive(m, pd["lam"])})
        if step % cfg["eval_every"] == 0:
            with torch.no_grad():
                r = {"step": step}
                for k, (xp, yp) in probes.items():
                    p = torch.sign(m(xp))

                    r[{"A":"accA","B":"accB","conflict":"prefA","mixed":"accM","A0":"accA0"}[k]] = (p == yp).float().mean().item()
                    r["c" + (k if k == "A0" else k[0].upper())] = torch.sigmoid(-yp * m(xp)).mean().item()
                with torch.no_grad():
                    yp, fp = probes["conflict"][1], m(probes["conflict"][0])
                    r["mA"] = (fp * yp).mean().item()        # mean signed margin toward A on conflict inputs
                r["a_norm"] = (m.a.out.weight if isinstance(m, TwoTower) else m.out.weight).norm().item()   # parity-pathway output scale
                if cfg.get("glog"):   # raw final state on parity inputs: length seen by the normalisation, input-independent part, input-specific part
                    m.keep_raw = True; m(probes["A0"][0]); m.keep_raw = False; zr = m.z_raw; mu = zr.mean(0)
                    r.update(g_len=zr.std(-1, unbiased=False).mean().item(), g_common=mu.norm().item(), g_spec=(zr - mu).pow(2).sum(-1).mean().sqrt().item(), g_yoke=float(m.yoke))
                log.append(r)
            if cfg.get("stop_A0") and step > pre["steps"]:
                k = cfg["stop_A0"]; post = [l for l in log if "accA0" in l and l["step"] > pre["steps"]]
                if len(post) >= k and all(l["accA0"] >= 0.95 for l in post[-k:]): break
            if cfg.get("stop_B") and len(log) >= cfg["stop_B"] and all(l["accB"] >= 0.95 for l in log[-cfg["stop_B"]:]): break
            if cfg.get("early_stop") and step > 0:
                last = log[-1]
                if last["accM"] > 0.99 and len(log) > cfg["early_stop"]:
                    if all(l["accM"] > 0.99 for l in log[-cfg["early_stop"]:]): break
        x, y = sample(n, SA, SB, pre["cond"] if step < pre["steps"] else cfg["cond"], cfg["bs"], g, lin, cfg.get("lam"))
        if cfg.get("post_zero") and step >= pre["steps"]: x = x.clone(); x[:, n:] = 0   # cue input silent after the switch
        if cfg.get("offset"):   # the cue acts only through the loss: hidden from the network, its vote is added to the logit
            u_ = torch.randn(lin["d"], generator=torch.Generator().manual_seed(777)); vote = torch.sign(x[:, n:] @ u_); x = x.clone(); x[:, n:] = 0
            loss = torch.nn.functional.softplus(-y * (m(x) + cfg["offset"] * vote)).mean()
        else: loss = torch.nn.functional.softplus(-y * m(x)).mean() if cfg.get("loss", "logistic") == "logistic" \
            else torch.clamp(1 - y * m(x), min=0).mean()
        if cfg.get("aux"):   # a second batch from another task on the same output (its own random stream, so the main batches are unchanged)
            if step == 0: g_aux = torch.Generator().manual_seed(cfg["data_seed"] + 5555)
            xq, yq = sample(n, SA, SB, "R" if cfg["aux"]["cond"] == "bit" else cfg["aux"]["cond"], cfg["aux"].get("bs", cfg["bs"]), g_aux, lin, cfg["aux"].get("lam"))
            if cfg["aux"]["cond"] == "bit": yq = xq[:, cfg["aux"]["k"]].clone(); xq = xq.clone(); xq[:, n:] = lin["alpha"]   # copy an input bit outside the parity; a constant cue input marks the task
            if cfg["aux"].get("zero"): xq = xq.clone(); xq[:, n:] = 0
            if cfg.get("repair"):   # one joint pass, so that a repair using the batch mean sees the whole batch
                fj = m(torch.cat([x, xq])); loss = torch.nn.functional.softplus(-y * fj[:len(x)]).mean(); la = torch.nn.functional.softplus(-yq * fj[len(x):]).mean()
            else: la = torch.nn.functional.softplus(-yq * m(xq)).mean()
            w = cfg["aux"].get("w")
            loss = loss + la if w is None else (1 - w) * loss + w * la      # w: share of the loss, for equal-budget comparisons
        if cfg.get("warmup"):
            for pg in opt.param_groups: pg["lr"] = cfg["lr"] * min(1.0, (step + 1) / cfg["warmup"])
        opt.zero_grad(); loss.backward(); opt.step()
        if cfg.get("repair") and "yoke" in cfg["repair"]:
            lt = torch.nn.functional.softplus(-y * twin(x)).mean(); topt.zero_grad(); lt.backward(); topt.step(); m.yoke = tl.pop() / m.route_sd0.item()
    final = None
    if lin and cfg.get("final_bins"):   # H7: conflict preference as a function of |u.z| at the end of training
        gq = torch.Generator().manual_seed(4321); xc, yc = sample(n, SA, SB, "conflict", 50000, gq, lin)
        u = torch.randn(lin["d"], generator=torch.Generator().manual_seed(lin.get("useed", 777))); u = u / u.norm()
        with torch.no_grad(): agreeP = (torch.sign(m(xc)) == yc).float()
        mag = (xc[:, n:] / lin["alpha"] @ u).abs(); order = torch.argsort(mag); ag = agreeP[order]; mg = mag[order]
        # best single threshold: parity iff |u.z| < theta  (accuracy over all thresholds)
        cum = torch.cumsum(ag, 0); N = len(ag); k = torch.arange(1, N + 1).float()
        acc = (cum + ((1 - ag).sum() - (k - cum))) / N      # parity-agree below, cue-agree above
        best = int(torch.argmax(acc)); bins = torch.tensor_split(ag, 10)
        final = dict(prefA=agreeP.mean().item(), best_threshold_acc=acc[best].item(), theta=mg[best].item(),
                     theta_quantile=(best + 1) / N, prefA_by_decile=[b.mean().item() for b in bins])
    return {"cfg": cfg, "log": log, "gdiag": gdlog, "pdiag": pdlog, "norms": norms, "final": final, "secs": time.time() - t0}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = json.loads(a.cfg)
    json.dump(run(cfg), open(a.out, "w"))
