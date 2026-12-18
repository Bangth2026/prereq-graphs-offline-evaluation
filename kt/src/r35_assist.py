"""Release 21: graph-level NG test on ASSISTments (2009-10 non-skill-builder, 2012-13): transition-built graph from the
answers outside random-order sets (as r34_graph_test.py), NG statistic from the same answers, set against the causal
edge term of r34_robust.py. Usage: python r35_assist.py a09 <csv> | a12 <parquet>"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r35_ngselect import edge_stats, graph_level, OUT
tag, path = sys.argv[1], sys.argv[2]; sub = int(sys.argv[3]) if len(sys.argv) > 3 else None  # sub: a random half of the learners
if tag == 'a09': d = pd.read_csv(path, low_memory=False, encoding='latin-1'); d['t'] = d['order_id']
else: d = pd.read_parquet(path); d['t'] = pd.to_datetime(d['start_time'], errors='coerce')
d = d[(d['original'] == 1) & d['skill_id'].notna() & ~d['type'].astype(str).str.startswith('Random')].copy()
d['skill_id'] = d['skill_id'].astype(str).str.split('_').str[0]; d['correct'] = (d['correct'] >= 1).astype(int)
G0 = json.load(open(f'{os.path.dirname(OUT)}/results_r34/graph_{tag}_s10.json'))
names = sorted(set(d.skill_id) | set(G0) | {a for v in G0.values() for a in v}); idx = {n: i for i, n in enumerate(names)}; K = len(names)
d = d.sort_values(['user_id', 't']); d = d.groupby('user_id', sort=False).head(200)
tr = pd.DataFrame(dict(user=d.user_id.values, kc=d.skill_id.map(idx).values, correct=d.correct.values))
if sub is not None:
    us = np.array(sorted(tr.user.unique())); keep = set(np.random.default_rng(12345 + sub).choice(us, len(us) // 2, replace=False))
    tr = tr[tr.user.isin(keep)].reset_index(drop=True)
G = np.zeros((K, K), np.float32)
for b, A in G0.items():
    for a in A: G[idx[a], idx[b]] = 1
T, W = edge_stats(tr, K)
res = dict(tag=tag, learners=int(tr.user.nunique()), answers=int(len(tr)), K=K, transition=graph_level(G, T, W, seed=9000 + (sub or 0)), half=sub)
rb = json.load(open(f'{os.path.dirname(OUT)}/results_r34/robust_{tag}.json')); res['causal_edge_term'] = rb['edge_term']
json.dump(res, open(f'{OUT}/assist_graphlevel_{tag}' + (f'_h{sub}' if sub is not None else '') + '.json', 'w'), indent=1); print(json.dumps(res))
