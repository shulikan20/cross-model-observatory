"""Aggregate p2-rule-transplant: best layer pair (a1 minus max control) per rule x donor x group, by pairing kind (self / qwen-qwen / cross-family). Exploratory: best-over-layers is an optimistic selection on val."""
import json,glob,numpy as np
from collections import defaultdict
Q={"qwen0.5b","qwen1.5b","qwen3b"}
agg=defaultdict(list); dose=defaultdict(list); struct=defaultdict(list)
import sys
RUN=sys.argv[1] if len(sys.argv)>1 else 'runs/p2-rule-transplant'
for p in sorted(glob.glob(RUN+'/*.json')):
    R=json.load(open(p)); B=R['recipient']; S=R['summary']
    cells=defaultdict(dict)
    for k,v in S.items():
        parts=k.split('|')
        if len(parts)==2 and parts[1]=='structured': struct[parts[0].split('/')[0]].append(v['mean'])
        if len(parts)!=5: continue
        rule,A,lay,g,vn=parts; cells[(rule,A,lay,g)][vn]=v['mean']
    best=defaultdict(lambda:-9); bestc={}
    for (rule,A,lay,g),c in cells.items():
        if 'a1' not in c: continue
        ctrl=max(c.get(x,0) for x in ('randrot','noise','shuffit'))
        key=(rule,A,g)
        if c['a1']-ctrl>best[key]: best[key]=c['a1']-ctrl; bestc[key]=c
    for (rule,A,g),v in best.items():
        fam=rule.split('/')[0]
        kind='self' if A==B else ('qwen-qwen' if A in Q and B in Q else 'cross-fam')
        agg[(fam,kind,g)].append(v)
        c=bestc[(rule,A,g)]
        if kind!='self' and v>0.2:
            seq=[c.get(a) for a in ('a0','a0.5','a1','a2','a4')]
            dose[(fam,kind,g)].append(all(x is not None for x in seq[:4]) and seq[0]<=seq[1]+0.05<=seq[2]+0.1 and seq[2]<=seq[3]+0.15)
for k in sorted(agg):
    v=agg[k]; print(f"{k[0]:9s} {k[1]:9s} {k[2]:6s} n={len(v):3d} median(best a1-ctrl)={np.median(v):+.2f}  frac>0.3={np.mean(np.array(v)>0.3):.2f}", f"dose_mono={np.mean(dose[k]):.2f} (n={len(dose[k])})" if dose.get(k) else "")
print({f:(round(float(np.median(v)),2),len(v)) for f,v in struct.items()})
