"""Release 20: do the edges of a transition-built KC graph predict the causal order effects of r34_order_effects.py?

The graph is built, as in Section 4.1 of the article, from the learners' first encounters of skills in the problem sets
that are NOT randomly ordered (linear sections, and in 2012-13 also mastery sections): an edge A->B when at least s
students meet B first directly after A, oriented by the larger count. Each causal pair (A,B) from a random-order set
is then labelled by the graph: forward edge (A->B), backward edge (B->A), or not linked. The edge term in causal units
is mean effect on forward-linked pairs minus the same mean under degree-preserving rewirings of the graph.
Usage: python r34_graph_test.py a09 <csv> | a12 <parquet> [s]"""
import sys, os, json, numpy as np, pandas as pd, networkx as nx
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r34'
tag, path = sys.argv[1], sys.argv[2]; S = int(sys.argv[3]) if len(sys.argv) > 3 else 10
if tag == 'a09':
    d = pd.read_csv(path, low_memory=False, encoding='latin-1'); d['t'] = d['order_id']
else:
    d = pd.read_parquet(path); d['t'] = pd.to_datetime(d['start_time'], errors='coerce')
L = d[~d['type'].astype(str).str.startswith('Random') & d['skill_id'].notna() & (d['original'] == 1)].copy()
L['skill_id'] = L['skill_id'].astype(str).str.split('_').str[0]
L = L.sort_values(['user_id', 't']).drop_duplicates(['user_id', 'skill_id'])
L['nxt'] = L.groupby('user_id')['skill_id'].shift(-1)
cnt = L.dropna(subset=['nxt']).groupby(['skill_id', 'nxt']).size()
G = nx.DiGraph()
for (a, b), c in cnt.items():
    if a == b or c < S: continue
    if cnt.get((b, a), 0) > c or (cnt.get((b, a), 0) == c and str(b) < str(a)): continue
    G.add_edge(a, b)
R = pd.read_parquet(f'{OUT}/order_pairs_{tag}.parquet'); R['a'] = R['a'].astype(str); R['b'] = R['b'].astype(str)
nodes = set(G.nodes); R = R[R.a.isin(nodes) & R.b.isin(nodes)].copy()
def lab(Gr):
    E = set(Gr.edges()); f = np.array([(a, b) in E for a, b in zip(R.a, R.b)]); bk = np.array([(b, a) in E for a, b in zip(R.a, R.b)]); return f, bk
w = 1 / R.se.values ** 2
def wmean(m): return float((w[m] * R.eff.values[m]).sum() / w[m].sum()) if m.any() else np.nan
f, bk = lab(G)
res = dict(tag=tag, s=S, nodes=G.number_of_nodes(), edges=G.number_of_edges(), pairs=int(len(R)), forward=int(f.sum()), backward=int(bk.sum()),
           eff_forward=wmean(f), eff_backward=wmean(bk), eff_unlinked=wmean(~f & ~bk), se_forward=float(w[f].sum() ** -0.5) if f.any() else None)
rng = np.random.default_rng(0); null = []
for r in range(200):
    H = nx.directed_edge_swap(G.copy(), nswap=4 * G.number_of_edges(), max_tries=100 * G.number_of_edges(), seed=int(rng.integers(1e9))) if G.number_of_edges() > 3 else G
    fr, _ = lab(H); null.append((wmean(fr), int(fr.sum())))
nv = np.array([x[0] for x in null], float)
res.update(null_mean=float(np.nanmean(nv)), null_q025=float(np.nanpercentile(nv, 2.5)), null_q975=float(np.nanpercentile(nv, 97.5)), null_forward_mean=float(np.mean([x[1] for x in null])),
           edge_term=float(res['eff_forward'] - np.nanmean(nv)) if res['forward'] else None)
# set-level bootstrap of the forward-minus-unlinked contrast
sets = R.set.unique(); bs = []
for r in range(1000):
    pick = rng.choice(sets, len(sets)); idx = np.concatenate([np.where(R.set.values == s_)[0] for s_ in pick])
    ff, bb, ww, ee = f[idx], bk[idx], w[idx], R.eff.values[idx]
    if ff.any() and (~ff & ~bb).any(): bs.append((ww[ff] * ee[ff]).sum() / ww[ff].sum() - (ww[~ff & ~bb] * ee[~ff & ~bb]).sum() / ww[~ff & ~bb].sum())
res.update(forward_minus_unlinked=float(res['eff_forward'] - res['eff_unlinked']) if res['forward'] else None, fmu_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None)
json.dump(res, open(f'{OUT}/graph_test_{tag}_s{S}.json', 'w'), indent=1); print(json.dumps(res))
