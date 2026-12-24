"""Addendum of docs/11_protocol_R1.md: is the adopted rule of a miss the one that was more readable before training?
python analysis/r1_misses_readability.py [raw dir]      A miss counts once per model; equal readability counts against the prediction."""
import glob, json, sys
from collections import defaultdict
from analysis.r1_analysis import score


def tally(out, read, key="acc"):
    """out: result of score(); read: {property: {key: value}}. -> {kind: [adopted rule more readable, n]} over clear pairs"""
    n = {"hit": [0, 0], "miss": [0, 0]}; rows = []
    for p, v in out.items():
        if v["clear"] and v["kind"] in n:
            harder = p[1] if v["easier"] == p[0] else p[0]
            adopted, other = (v["easier"], harder) if v["kind"] == "hit" else (harder, v["easier"])
            ok = read[adopted][key] > read[other][key]
            n[v["kind"]][0] += ok; n[v["kind"]][1] += 1
            rows.append((v["kind"], adopted, other, read[adopted][key], read[other][key], ok))
    return n, rows


def main(raw):
    R = json.load(open("runs/R1_readability.json")); data = defaultdict(list)
    for f in glob.glob(raw + "/*.jsonl"):
        data[f.split("/")[-1].split(".")[0].replace("__", "/")] += [json.loads(x) for x in open(f)]
    for key in ("acc", "gap"):
        tot = [0, 0]
        for m, rows in sorted(data.items()):
            n, r = tally(score(rows)[0], R[m], key); tot = [tot[i] + n["miss"][i] for i in (0, 1)]
            print(f"{key} {m}: adopted rule more readable in {n['miss'][0]}/{n['miss'][1]} misses, {n['hit'][0]}/{n['hit'][1]} hits")
            for x in r:
                if x[0] == "miss":
                    print(f"    adopted {x[1]} ({x[3]:.2f}) over easier {x[2]} ({x[4]:.2f})")
        verdict = "NO MISSES" if not tot[1] else "MET" if 3 * tot[0] >= 2 * tot[1] else "NOT MET"
        print(f"{key}: all misses {tot[0]}/{tot[1]}" + (f"  PREDICTION: {verdict}" if key == "acc" else "  (secondary)"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/R1_rule_choice/raw")
