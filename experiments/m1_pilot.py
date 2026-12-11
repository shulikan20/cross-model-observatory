"""Val-only pilot: one pair, a few layer cells, all conditions. Debugging only."""
import sys, yaml, numpy as np, time
import os; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from experiments.m1_platos_key import *
from lab.data import counterfact as cf
A, B = sys.argv[1], sys.argv[2]
cells = [tuple(map(int, c.split(','))) for c in sys.argv[3:]]
cfg = yaml.safe_load(open(f'{ROOT}/configs/m1.yaml'))
ctx = Ctx(cfg, f'{ROOT}/runs/2026-12-11_m1-platos-key-v2', print)
ctx.facts = cf.read_jsonl(f'{ROOT}/data/facts_v2.jsonl')
model, tok = models.load(B); ctx._cur_meta = ctx.meta(B)
joint = ctx.joint_ids([A, B]); train = {i for i in joint if ctx.facts[i]['split'] == 'train'}
sw = build_swaps(ctx.facts, joint, 'val', np.random.default_rng(0), 150)
print('joint', len(joint), 'train', len(train), 'val swaps', len(sw))
for lA, lB in cells:
    t0 = time.time()
    conds = {k: swap_vectors(ctx, k, A, B, lA, lB, train, sw) for k in ['no_patch', 'self_swap', 'transfer'] + CONTROLS}
    r = evaluate(ctx, model, tok, sw, lB, conds, 64)
    print((lA, lB), ' '.join(f"{k}={v[0].mean():.3f}/{v[1].mean():.2f}" for k, v in r.items()), f'{time.time()-t0:.0f}s')
    for i in range(6):
        s, t = sw[i]
        print('   ', ctx.facts[s]['prompt'], '| tgt', ctx.facts[t]['answer'], '| self:', r['self_swap'][2][i][:25], '| tr:', r['transfer'][2][i][:25], '| mean:', r['mean_key'][2][i][:25])
