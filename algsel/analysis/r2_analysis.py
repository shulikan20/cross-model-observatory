"""Analysis fixed in docs/13_protocol_R2.md.   python analysis/r2_analysis.py"""
import glob, json
import numpy as np

SEEDS = 3


def table(rows, seeds=SEEDS):
    """-> ({pair: winner or None}, {rule: median code length alone}, {pair: shares of the first rule})"""
    rows = [x for x in rows if x["seed"] < seeds]; share, ok, bits = {}, {}, {}
    for x in rows:
        r = tuple(x["rule"])
        if len(r) == 1:
            bits.setdefault(r[0], []).append(x["bits"])
        else:
            share.setdefault(r, []).append(x["ev"][-1][2]); ok.setdefault(r, []).append(x["ev"][-1][1])
    win = {}
    for p, s in share.items():
        s = np.array(s); assert len(s) == seeds
        win[p] = None if min(ok[p]) < .9 else p[0] if (s >= .6).all() else p[1] if (s <= .4).all() else None
    return win, {k: float(np.median(v)) for k, v in bits.items()}, share


def flips(base, other):
    both = [p for p in base if base[p] and other[p]]
    return [p for p in both if base[p] != other[p]], len(both)


def gate(n, both, control):
    """n, both: {method: flips}, {method: pairs decided under both}"""
    if any(n[m] >= 6 and n[m] >= control + 4 for m in n):
        return "GO ON"
    return "UNDECIDED" if all(both[m] < 40 for m in n) else "STOP"


def main():
    load = lambda pat: [json.loads(x) for f in glob.glob(pat) for x in open(f)]  # noqa: E731
    B, _, _ = table(load("runs/R1_rule_choice/raw/EleutherAI__pythia-70m.*.jsonl")); n, both = {}, {}
    for m in ("adamw_fast", "sgd", "lora"):
        rows = load(f"runs/R2_rule_method/raw/{m}.*.jsonl"); assert len({(tuple(x["rule"]), x["seed"]) for x in rows}) == len(rows) == SEEDS * 78, (m, len(rows))
        W, bits, share = table(rows); f, both[m] = flips(B, W); n[m] = len(f)
        right = sum(bits[W[p]] < bits[B[p]] for p in f)
        dec = [p for p in W if W[p]]; easy = sum(W[p] == min(p, key=lambda r: bits[r]) for p in dec)
        print(f"{m}: decided {len(dec)}/66, decided under both {both[m]}, flips {n[m]}; flipped to the rule easier under this method {right}/{n[m]}; easier rule adopted in {easy}/{len(dec)} decided pairs")
        for p in f:
            print("   ", p, "baseline", B[p], "->", W[p], [round(s, 2) for s in share[p]])
    c = n.pop("adamw_fast"); both.pop("adamw_fast"); print("GATE:", gate(n, both, c))


if __name__ == "__main__":
    main()
