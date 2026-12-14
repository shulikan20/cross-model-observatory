"""Score SC-1 / H-064 (FINDINGS 2026-12-14 SC-1 expectations)."""
import glob, json, os, sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-select-compute"
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); R = d["rows"]; B = list(d["bands"])
    RD = lambda k: (float(np.mean([sum(r[k][:2]) for r in R])), float(np.mean([sum(r[k][4:]) for r in R])))
    print(f"\n== {d['model']} (L={d['L']}, n={len(R)})")
    for st in ("cap", "plain"):
        r0, d0 = RD(f"{st}|base"); print(f"  {st}: base R {r0:.2f} D {d0:.2f}")
        for comp in ("attn", "mlp"):
            for ps in ("q", "post"):
                print(f"   {comp:4s} {ps:4s} " + " ".join(f"{b}:{RD(f'{st}|{comp}|{ps}|{b}')[0]:.2f}/{RD(f'{st}|{comp}|{ps}|{b}')[1]:.2f}" for b in B))
    r0, _ = RD("cap|base")
    gate = r0 <= 0.3 and RD("plain|base")[0] >= 0.6
    best = max(B[:-1], key=lambda b: RD(f"cap|attn|q|{b}")[0])
    rA, dA = RD(f"cap|attn|q|{best}")
    p1 = rA - r0 >= 0.3 and dA <= 0.15
    bm = max(B[:-1], key=lambda b: RD(f"cap|mlp|post|{b}")[1])     # post-operand positions (after the smoke)
    rM, dM = RD(f"cap|mlp|post|{bm}")
    p2 = dM >= 0.3
    first = lambda comp: next((b for b in B[:-1] if RD(f"plain|{comp}|post|{b}")[1] >= 0.5), None)
    print(f"  gate (cap R <= 0.3, plain R >= 0.6): {gate}")
    print(f"  P1 selection: best attn band {best} R {rA:.2f} (gain {rA - r0:+.2f}) D {dA:.2f} -> {p1}")
    print(f"  P2 result in MLP: best MLP band {bm} R {rM:.2f} D {dM:.2f} -> {p2}")
    fa, fm = first("attn"), first("mlp")
    fr = min([B.index(b) for b in (fa, fm) if b] or [99])
    p3 = fr > B.index(best)
    print(f"  plain reference: first post-operand band moving the donor's result (D >= 0.5): attn {fa}, mlp {fm}")
    print(f"  P3 order (first result band after the selection band {best}): {p3}")
    print(f"  VERDICT {d['model']}: gate {gate} P1 {p1} P2 {p2} P3 {p3}")
