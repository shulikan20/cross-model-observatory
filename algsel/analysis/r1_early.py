"""Is the gate of docs/11_protocol_R1.md already fixed by the two complete models, whatever the third shows?
Prints only the answer.   python analysis/r1_early.py [raw dir]"""
import glob, json, sys
from collections import defaultdict
from analysis.r1_analysis import SEEDS, score


def early(outs, need=4, clear=20):
    """outs: results of score() for the two complete models. A third model can add one miss per pair, never remove one."""
    miss = [{p for p, v in o.items() if v["clear"] and v["kind"] == "miss"} for o in outs]
    if any(sum(v["clear"] for v in o.values()) < clear for o in outs):
        return "NOT SETTLED"
    if len(miss[0] & miss[1]) >= need:
        return "SETTLED: GO ON"
    if len(miss[0] | miss[1]) < need:
        return "SETTLED: STOP"
    return "NOT SETTLED"


if __name__ == "__main__":
    data = defaultdict(list)
    for m in ("openai-community__gpt2", "EleutherAI__pythia-70m"):
        for f in glob.glob((sys.argv[1] if len(sys.argv) > 1 else "runs/R1_rule_choice/raw") + f"/{m}.*.jsonl"):
            data[m] += [json.loads(x) for x in open(f)]
        assert len({(tuple(x["rule"]), x["seed"]) for x in data[m]}) == len(data[m]) == SEEDS * 78
    print(early([score(r)[0] for r in data.values()]))
