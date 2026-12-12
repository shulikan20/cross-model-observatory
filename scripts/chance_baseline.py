"""Majority-answer chance baseline for M1 val swaps: hit rate of always answering the most frequent
train answer of the relation, on exactly the swap sets the sweep used. No model is run.

    python scripts/chance_baseline.py
"""
import sys, json, glob, os, numpy as np, yaml
sys.path.insert(0, '.')
from lab.data import counterfact as cf
from lab.metrics import normalize
from lab.swaps import build_swaps
run = 'runs/2026-12-11_m1-platos-key-v4'
cfg = yaml.safe_load(open(f'{run}/config.yaml'))
facts = cf.read_jsonl(cfg['dataset']['facts_path'])
sel = set(json.load(open(f'{run}/selection.json'))['relations'])
bad = set(json.load(open(f'{run}/selection.json'))['outlier_ids'])
from experiments.m1_platos_key import cache_dir
rec = {m: np.array(json.load(open(os.path.join(cache_dir(cfg, m), 'meta.json')))['recall'], bool) for m in cfg['models']}
# majority answer per relation, from train facts only
from collections import Counter
maj = {}
for r in sel:
    c = Counter(normalize(f['answer']) for f in facts if f['relation'] == r and f['split'] == 'train')
    maj[r] = c.most_common(1)[0][0]
for p in sorted(glob.glob(f'{run}/sweep/*__*.json')):
    if 'selfswap' in p: continue
    d = json.load(open(p)); A, B = d['donor'], d['recipient']
    joint = {f['id'] for f in facts if f['relation'] in sel and f['id'] not in bad and rec[A][f['id']] and rec[B][f['id']]}
    sw = build_swaps(facts, joint, 'val', np.random.default_rng(cfg['seed'] + 1), cfg['sweep']['max_val_swaps'])
    base = np.mean([normalize(facts[t]['answer']) == maj[facts[t]['relation']] for _, t in sw])
    v = d['val_diag']
    ctrls = {k: round(v[k]['acc'], 3) for k in ['random_rotation', 'shuffled_fit', 'unmapped', 'mean_key']}
    print(f"{A}->{B}: n={len(sw)} majority-answer chance={base:.3f} ctrls={ctrls}")
