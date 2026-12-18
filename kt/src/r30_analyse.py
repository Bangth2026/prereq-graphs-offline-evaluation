"""Release 16.0.0 (reviewer report on V5, P4): what the positive edge term of the calibrated free form measures on
DBE-KT22. (a) Correlation across linked KCs of the first-attempt proportion correct and of the world's BKT parameters
(g, s, l, pi), against the degree-preserving rewiring; first-encounter rank gap along edges. (b) The free corpus with the
instructor relations oriented against first encounter (rev) and at random (rnd): edge term true - DP(true) and paired
changes from the first-encounter orientation (r29). Output: results_r30/orientation.json"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r27_analyse import edge, summ, paired
from r5_controls import load, rewire
import r14_controls as R14, r20_sim as S
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r30'; os.makedirs(OUT, exist_ok=True)
res = {}
W = S.load_world('sim_dbe'); wn = {n: i for i, n in enumerate(W['names'])}
for f in ('free', 'learnonly', 'gated'):
    df = load(f'dbe_kt22_bkc_{f}', 1.0, 0); K = int(df.kc.max()) + 1; names = R14.kc_names(df, K); idx = {n: i for i, n in enumerate(names)}
    tr = df[df.split == 'train']; first = tr.drop_duplicates(['user', 'kc']); pc = first.groupby('kc').correct.mean().reindex(range(K)).values
    A = np.zeros((K, K), np.float32)
    for a, b in json.load(open(f'{REPO}/data/dbe_kt22_bkc_{f}_true.json'))['pairs']: A[idx[a], idx[b]] = 1
    dps = [rewire(A, seed=1000 + s)[0] for s in range(5)]; perm = np.array([wn[n] for n in names])
    def cor(B, v):
        a, b = np.nonzero(B); x = v[a]; y = v[b]; m = ~(np.isnan(x) | np.isnan(y)); return float(np.corrcoef(x[m], y[m])[0, 1])
    r = {}
    for key in ('first_attempt_correct', 'g', 's', 'l', 'pi'):
        v = pc if key == 'first_attempt_correct' else W[key][perm]; r[key] = dict(graph=cor(A, v), rewired=float(np.mean([cor(D, v) for D in dps])))
    rk = R14.first_encounter_rank(tr, K)
    gap = lambda B: float(np.mean(np.abs(rk[np.nonzero(B)[0]] - rk[np.nonzero(B)[1]])))
    r['first_encounter_rank_gap'] = dict(graph=gap(A), rewired=float(np.mean([gap(D) for D in dps])))
    res[f'correlations_{f}'] = r
P = {'fe': edge(f'{REPO}/runs_r29/bkc', 'dbe_kt22_bkc_free', 50, 'true_emb', 'true_dp_emb', range(10))}
for v in ('rev', 'rnd'):
    P[v] = edge(f'{REPO}/runs_r30/bkc', f'dbe_kt22_bkc_free{v}', 50, 'true_emb', 'true_dp_emb', range(10)); res[f'edge_{v}'] = summ(P[v])
res['edge_first_encounter'] = summ(P['fe'])
res['paired'] = {f'{v} - first-encounter': paired(P[v], P['fe']) for v in ('rev', 'rnd')}
json.dump(res, open(f'{OUT}/orientation.json', 'w'), indent=1)
f = lambda t: (None if t.get('mean') is None else round(t['mean'], 4), round(t.get('lo') or np.nan, 4), round(t.get('hi') or np.nan, 4), t.get('n'))
for k in ('edge_first_encounter', 'edge_rev', 'edge_rnd'): print(k, 'pooled', f(res[k]['pooled']), 'within', f(res[k]['within_kc']))
for k, v in res['paired'].items(): print(k, f(v['pooled']), f(v['within_kc']))
print(json.dumps({k: v for k, v in res.items() if k.startswith('corr')}, indent=0))
