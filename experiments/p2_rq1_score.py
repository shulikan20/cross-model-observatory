"""Score RQ1 (fixed before any effect is seen; FINDINGS pre-registration "RQ1").

Per model:
  eligibility  target: used >= 80% and >= 5 used; size targets additionally >= 3 used in each operand order.
               source S2 (ex_mm / ex_fs): used >= 80% in EACH operand order on its own val pairs.
               reach gate: a target counts for a criterion only where the S1 code of that criterion moves it
               (mean E >= 0.3 with 95% CI lower bound > 0) -- otherwise the target cannot discriminate sources.
  estimands    dose E at alpha 1 (directional: size source on size target = toward larger; position source on
               position target = toward first); order-signed 'toward larger' / 'toward first' for cross-criterion
               cells; interchange flip fraction x1 (rank 1) and xk (rank 3); neutral-rule shift D(1) - D(sham)
               toward the larger (size sources) or toward the first operand (position sources).
  CIs          bootstrap over items (4000), 95%; TOST +-0.15 for null claims.
Verdicts per model and criterion:
  SIZE (S2 eligible):  C if S2/S1 >= 0.5 on >= 2/3 reach targets AND S3/S1 <= 0.5 on >= 2/3;
                       K if S3/S1 >= 0.7 on >= 2/3, or S2 eligible and S2/S1 < 0.25 on >= 2/3 while S3/S1 >= 0.5;
                       MIXED if S2/S1 >= 0.5 and S3/S1 >= 0.7 on >= 2/3; else UNDECIDED.
  SIZE (S2 ineligible): only K-vs-notK: K if S3/S1 >= 0.7 on >= 2/3; NOT_K if S3/S1 <= 0.5 on >= 2/3 and the S3
                       interchange x1 < 0.2 where S1 x1 >= 0.5; else UNDECIDED.
  POSITION: same rules with ex_fs / cx_pos / firstsec on fs2 and nm_first (and nm_ftie).
  H-078: on nm_more (if eligible and S1-reached... see note) ratio R = E_S1(nm_more) / E_S1(mm2):
                       killed if R >= 0.5; supported if R < 0.25 with nm_more eligible; else open.
                       Note: nm_more is exempt from the reach gate (the gate is what H-078 measures).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SIZE_T, POS_T = ["mm2", "an_big", "nm_more"], ["fs2", "nm_first", "nm_ftie"]
SRC = {"size": ("maxmin", "ex_mm", "cx_size"), "pos": ("firstsec", "ex_fs", "cx_pos")}
MARGIN, B = 0.15, 4000
rng = np.random.default_rng(0)


def ci(xs):
    xs = np.asarray([x for x in xs if np.isfinite(x)], float)
    if len(xs) < 3:
        return dict(n=len(xs), mean=float("nan"), lo=float("nan"), hi=float("nan"), equiv=False)
    m = rng.choice(xs, (B, len(xs))).mean(1)
    return dict(n=len(xs), mean=float(xs.mean()), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)),
                equiv=bool(np.quantile(m, .05) > -MARGIN and np.quantile(m, .95) < MARGIN))


def _first_hi(T, r):
    if r.get("first_hi") is not None:
        return r["first_hi"]
    try:
        from experiments.p2_rf2_score import first_higher
        return first_higher(T, r["item"])
    except Exception:
        return None


def score_model(d):
    rows = d["rows"]
    by = {}
    for r in rows:
        by.setdefault(r["target"], []).append(r)
    out = dict(model=d["model"], elig={}, src_elig={}, cells={}, neutral={}, verdict={})
    for T, R in by.items():
        U = [r for r in R if r["used"]]
        oc = {o: sum(r["clean_first"] == o for r in U) for o in (True, False)}
        oa = {o: sum(r["clean_first"] == o for r in R) for o in (True, False)}
        ok = len(U) >= 5 and len(U) / len(R) >= 0.8
        if T in SIZE_T:
            ok = ok and min(oc.values()) >= 3
        out["elig"][T] = dict(eligible=bool(ok), used=f"{len(U)}/{len(R)}", order_used={str(k): f"{oc[k]}/{oa[k]}" for k in oc})
        if T in ("ex_mm", "ex_fs"):
            # FIX 2026-12-15 (post-look, flagged in FINDINGS): for position rules clean_first is constant, so one
            # "order" is empty (0/0) and the frozen all() failed trivially. Empty orders are now skipped.
            out["src_elig"][T] = bool(all(oc[o] / oa[o] >= 0.8 for o in (True, False) if oa[o]))
    for T, R in by.items():
        if not out["elig"].get(T, {}).get("eligible") or T in ("maxmin", "firstsec", "ex_mm", "ex_fs"):
            continue
        U = [r for r in R if r["used"]]
        if "x_full" not in U[0]:  # competence-only rows (screens): no intervention data
            continue
        crit = "size" if T in SIZE_T else "pos"
        for kind, srcs in SRC.items():
            for s in srcs + ("opswap", "rand0", "own"):
                k = f"dose:{s}|1"
                if k not in U[0]:
                    continue
                if kind == crit or s in ("opswap", "rand0", "own"):
                    xs = [r[k] for r in U]
                    est = "direct"
                else:  # cross-criterion: order-signed
                    # FIX 2026-12-15 (post-look, flagged; no verdict uses these cells): on position targets the
                    # frozen code signed by clean_first, which is constant there, so 'toward larger' was really
                    # 'toward first'. Now signed by first_hi (+1 first larger, -1 smaller); ties/unknown dropped.
                    xs = [r[k] * (1 if r["clean_first"] else -1) for r in U] if crit == "size" else \
                         [r[k] * fh for r in U for fh in [_first_hi(T, r)] if fh]
                    est = "toward first" if kind == "pos" else "toward larger"
                    if T == "nm_ftie":
                        continue
                out["cells"][f"{T}|{s}|dose"] = dict(ci(xs), est=est)
                for x in ("x1", "xk"):
                    if f"{x}:{s}" in U[0] and (kind == crit or s in ("rand0", "own")):
                        out["cells"][f"{T}|{s}|{x}"] = ci([r[f"{x}:{s}"] for r in U])
        out["cells"][f"{T}|full|x"] = ci([r["x_full"] for r in U])
    N = d.get("neutral", [])
    if N:
        for k in [k for k in N[0] if "|" in k and k.endswith("|1")]:
            s = k.split("|")[0]
            if s in SRC["pos"]:
                xs = [(r[k] - r["sham"]) * (1 if r["first_larger"] else -1) for r in N]
                est = "toward first"
            else:
                xs = [r[k] - r["sham"] for r in N]
                est = "toward larger"
            out["neutral"][s] = dict(ci(xs), est=est)

    def ratio(T, s, s1):
        a, b = out["cells"].get(f"{T}|{s}|dose"), out["cells"].get(f"{T}|{s1}|dose")
        return a["mean"] / b["mean"] if a and b and b["mean"] > 0 else float("nan")

    for crit, (s1, s2, s3) in SRC.items():
        Ts = [T for T in (SIZE_T if crit == "size" else POS_T)
              if f"{T}|{s1}|dose" in out["cells"] and out["cells"][f"{T}|{s1}|dose"]["mean"] >= 0.3
              and out["cells"][f"{T}|{s1}|dose"]["lo"] > 0]
        r2 = {T: ratio(T, s2, s1) for T in Ts}; r3 = {T: ratio(T, s3, s1) for T in Ts}
        n = len(Ts); need = max(1, int(np.ceil(2 * n / 3))) if n else 0
        cnt = lambda d, f: sum(1 for v in d.values() if np.isfinite(v) and f(v))  # noqa: E731
        s2ok = out["src_elig"].get(s2, False)
        x1 = {T: (out["cells"].get(f"{T}|{s1}|x1", {}).get("mean"), out["cells"].get(f"{T}|{s3}|x1", {}).get("mean")) for T in Ts}
        if n == 0:
            v = "UNREADABLE (no reach target)"
        elif s2ok:
            if cnt(r2, lambda v: v >= 0.5) >= need and cnt(r3, lambda v: v >= 0.7) >= need:
                v = "MIXED"
            elif cnt(r2, lambda v: v >= 0.5) >= need and cnt(r3, lambda v: v <= 0.5) >= need:
                v = "C"
            elif cnt(r3, lambda v: v >= 0.7) >= need or (cnt(r2, lambda v: v < 0.25) >= need and cnt(r3, lambda v: v >= 0.5) >= need):
                v = "K"
            else:
                v = "UNDECIDED"
        else:
            if cnt(r3, lambda v: v >= 0.7) >= need:
                v = "K (S2 ineligible)"
            elif cnt(r3, lambda v: v <= 0.5) >= need and all(
                    (a is None or a < 0.5) or (b is not None and b < 0.2) for a, b in x1.values()):
                v = "NOT_K (S2 ineligible)"
            else:
                v = "UNDECIDED (S2 ineligible)"
        out["verdict"][crit] = dict(verdict=v, reach_targets=Ts, s2_eligible=s2ok, r_s2=r2, r_s3=r3, x1_s1_s3=x1)
    mm2, nmm = out["cells"].get("mm2|maxmin|dose"), out["cells"].get("nm_more|maxmin|dose")
    if out["elig"].get("nm_more", {}).get("eligible") and mm2 and nmm and mm2["mean"] > 0:
        R = nmm["mean"] / mm2["mean"]
        out["verdict"]["H-078"] = dict(R=R, verdict="killed" if R >= 0.5 else ("supported" if R < 0.25 else "open"))
    else:
        out["verdict"]["H-078"] = dict(verdict="unreadable (nm_more ineligible or mm2 missing)")
    return out


def main(run="p2-rq1"):
    RUN = os.path.join(ROOT, "runs", run)
    res, lines = {}, []
    for fn in sorted(os.listdir(RUN)):
        if not fn.endswith(".json") or fn.startswith(("score", "config")):
            continue
        d = json.load(open(os.path.join(RUN, fn)))
        o = score_model(d); res[o["model"]] = o
        lines.append(f"== {o['model']}")
        lines.append("  eligibility: " + ", ".join(f"{T}:{'Y' if e['eligible'] else 'n'}({e['used']})" for T, e in o["elig"].items()))
        lines.append(f"  S2 source eligible: {o['src_elig']}")
        for k, c in sorted(o["cells"].items()):
            lines.append(f"  {k:28s} n{c['n']:3d} {c['mean']:+.2f} [{c['lo']:+.2f},{c['hi']:+.2f}]{' equiv' if c['equiv'] else ''} {c.get('est', '')}")
        for s, c in o["neutral"].items():
            lines.append(f"  neutral {s:10s} n{c['n']:3d} {c['mean']:+.2f} [{c['lo']:+.2f},{c['hi']:+.2f}] {c['est']}")
        for crit, v in o["verdict"].items():
            lines.append(f"  VERDICT {crit}: {json.dumps(v, default=float)}")
    json.dump(res, open(os.path.join(RUN, "score.json"), "w"), indent=1, default=float)
    open(os.path.join(RUN, "score.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["p2-rq1"]))
