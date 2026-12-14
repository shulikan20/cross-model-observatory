"""Score LS-2 / H-065 (FINDINGS 2026-12-14 LS-2 expectations)."""
import glob, json, os, sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-lang-stages2"
EARLY = {"qwen1.5b": 22, "qwen3b": 32, "olmo1b": 13, "smollm1.7b": 19}
sh = lambda v: (lambda e: e / e.sum())(np.exp(np.array(v) - max(v)))
MATCH = {"en": "en-en-en", "de-en-en": "de-en-en", "de": "de-de-de", "en-de-de": "en-de-de"}
ok = []
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); m = d["model"]; R = d["rows"]
    print(f"\n== {m}")
    adv = {}
    for rk in ("en", "de-en-en", "de", "en-de-de"):
        rows = [x for x in R if x["R"] == rk]
        out_de = rk in ("de", "en-de-de")
        own = np.mean([sh(x["base"])[3 if out_de else 2] for x in rows])
        trans = np.mean([sh(x["base"])[2 if out_de else 3] for x in rows])
        line = f"  R={rk:9s} own answer in frame language {own:.2f} (in the other language {trans:.2f}) |"
        for l in d["layers"]:
            cs = np.mean([sum(sh(x['patch'][f'same@{l}'])[:2]) for x in rows]); cf = np.mean([sum(sh(x['patch'][f'frame@{l}'])[:2]) for x in rows])
            line += f" L{l}: same {cs:.2f} frame {cf:.2f};"
            if l == EARLY[m]:
                adv[rk] = (cf - cs, own)
        print(line)
    a_m = np.mean([adv["en"][0], adv["de"][0]]); a_x = np.mean([adv["de-en-en"][0], adv["en-de-de"][0]])
    gate = min(v[1] for v in adv.values()) >= 0.5
    c1 = a_m >= 0.15; c2 = a_x <= 0.5 * a_m
    print(f"  early layer {EARLY[m]}: frame advantage, matched-language recipients {a_m:+.2f}; mixed (facts in the donor frame's language) {a_x:+.2f}; gate {gate}; replication {c1}; copy prediction {c2}")
    ok.append((m, gate, c1, c2))
el = [o for o in ok if o[1] and o[2]]
print(f"\neligible (gate and advantage replicated) {len(el)}; copy prediction met {sum(o[3] for o in el)}/{len(el)}")
