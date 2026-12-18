"""Release 12.0.0: is the map's edge term on Junyi a difficulty effect? Within-KC first-attempt AUC (weighted by
first attempts, KCs with both outcomes) of map against DP(map), and of G against DP(G), from the prediction files of
the corpus-matched worlds (runs_r26/cmpc) and the cross-fitted real Junyi runs (runs_r26/cf). Pooled first-attempt
AUC can rise when a model ranks KC difficulty better; within-KC AUC cannot.
Also: correlation of KC difficulty between map neighbours and between neighbours in DP(map).
Output: results_r26/withinkc.json"""
import os, glob, json, numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import t as tdist
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r26'


def wkc(path):
    z = np.load(path); m = z['new'].astype(bool); p, y, k = z['p'][m], z['y'][m], z['kc'][m]
    num = 0.0; den = 0
    for kk in np.unique(k):
        s = k == kk
        if 0 < y[s].sum() < s.sum(): num += roc_auc_score(y[s], p[s]) * s.sum(); den += s.sum()
    return num / den, float(roc_auc_score(y, p))


def tint(v):
    v = np.asarray(v); n = len(v); se = v.std(ddof=1) / np.sqrt(n); q = tdist.ppf(0.975, n - 1)
    return dict(mean=float(v.mean()), lo=float(v.mean() - q * se), hi=float(v.mean() + q * se), n=n, pos=int((v > 0).sum()))


def pairs(pat, a, b):
    out = {'pooled': [], 'within_kc': []}
    for pa in sorted(glob.glob(pat.format(cond=a))):
        pb = pa.replace(f'__{a}__', f'__{b}__')
        if not os.path.exists(pb): continue
        wa, qa = wkc(pa); wb, qb = wkc(pb); out['within_kc'].append(wa - wb); out['pooled'].append(qa - qb)
    return {k: tint(v) for k, v in out.items() if len(v) > 1}


res = {}
for w in ('junyi_cmpc_a0', 'junyi_cmpc_a2p27', 'junyi_cmpc_a6'):
    res[w] = pairs(f'{REPO}/runs_r26/cmpc/{w}__f10__s*__{{cond}}__steps_pred.npz', 'map_emb', 'map_dp_emb')
res['junyi_cf map'] = pairs(f'{REPO}/runs_r26/cf/cf*/junyi__f10__s*__{{cond}}__steps_pred.npz', 'map_emb', 'map_dp_emb')
res['junyi_cf G'] = pairs(f'{REPO}/runs_r26/cf/cf*/junyi__f10__s*__{{cond}}__steps_pred.npz', 'support_emb', 'dp_emb')
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import rewire
import pandas as pd
z = np.load(f'{OUT}/papfa_map.npz'); A = z['A'] > 0; dp = rewire(z['A'].astype(np.float32), seed=1000)[0] > 0
d = pd.read_parquet(f'{REPO}/data/junyi.parquet').groupby('user', sort=False).head(200)
fr = d.drop_duplicates(['user', 'kc']).groupby('kc').correct.mean().reindex(range(A.shape[0])).values
for nm, G in (('map', A), ('dp_map', dp)):
    i, j = np.nonzero(G); ok = ~np.isnan(fr[i]) & ~np.isnan(fr[j])
    res[f'difficulty_corr_{nm}'] = dict(first_rate=float(np.corrcoef(fr[i][ok], fr[j][ok])[0, 1]), papfa_beta=float(np.corrcoef(z['beta'][i], z['beta'][j])[0, 1]))
json.dump(res, open(f'{OUT}/withinkc.json', 'w'), indent=1)
for k, v in res.items(): print(k, {kk: (round(x['mean'], 4), round(x['lo'], 4), round(x['hi'], 4), x['pos'], x['n']) if isinstance(x, dict) and 'mean' in x else x for kk, x in v.items()} if isinstance(v, dict) else v)

# paired difference alpha = 6 minus alpha = 0 of the map's edge term, by subsample (ten subsamples each)
D = {'pooled': [], 'within_kc': []}
for s in range(10):
    v = {}
    for w in ('junyi_cmpc_a6', 'junyi_cmpc_a0'):
        a = wkc(f'{REPO}/runs_r26/cmpc/{w}__f10__s{s}__map_emb__steps_pred.npz'); b = wkc(f'{REPO}/runs_r26/cmpc/{w}__f10__s{s}__map_dp_emb__steps_pred.npz')
        v[w] = (a[0] - b[0], a[1] - b[1])
    D['within_kc'].append(v['junyi_cmpc_a6'][0] - v['junyi_cmpc_a0'][0]); D['pooled'].append(v['junyi_cmpc_a6'][1] - v['junyi_cmpc_a0'][1])
res['alpha6_minus_alpha0'] = {k: tint(x) for k, x in D.items()}
json.dump(res, open(f'{OUT}/withinkc.json', 'w'), indent=1); print(res['alpha6_minus_alpha0'])
