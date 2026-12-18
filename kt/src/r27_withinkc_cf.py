"""Release 13.0.0 (reviewer report on V1, M3): within-KC edge terms on cross-fitted Junyi with the SAME interval as the
pooled terms (t over the five fold means, 4 df), the within-KC contrast map - G, and per-learner AUC.
Within-KC AUC: AUC per KC over first attempts, weighted by first attempts, KCs with both outcomes (r26_withinkc.wkc).
Output: results_r27/withinkc_cf.json"""
import os, glob, json, numpy as np, sys
from scipy.stats import t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r26_withinkc import wkc
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r27'; os.makedirs(OUT, exist_ok=True)


def tint(v, level=0.95):
    v = np.asarray(v, float); n = len(v); se = v.std(ddof=1) / np.sqrt(n); q = tdist.ppf(1 - (1 - level) / 2, n - 1)
    return dict(mean=float(v.mean()), lo=float(v.mean() - q * se), hi=float(v.mean() + q * se), n=n, pos=int((v > 0).sum()))


C = {}
for f in range(5):
    for s in range(3):
        for c in ('empty', 'support_emb', 'dp_emb', 'map_emb', 'map_dp_emb'):
            C[(f, s, c)] = wkc(f'{REPO}/runs_r26/cf/cf{f}/junyi__f10__s{s}__{c}__steps_pred.npz')
res = {}
for nm, (a, b) in {'map - DP(map)': ('map_emb', 'map_dp_emb'), 'G - DP(G)': ('support_emb', 'dp_emb'), 'map - G': ('map_emb', 'support_emb'),
                   'map - empty': ('map_emb', 'empty'), 'G - empty': ('support_emb', 'empty')}.items():
    r = {}
    for j, lab in ((0, 'within_kc'), (1, 'pooled')):
        units = {(f, s): C[(f, s, a)][j] - C[(f, s, b)][j] for f in range(5) for s in range(3)}
        fm = [np.mean([units[(f, s)] for s in range(3)]) for f in range(5)]
        r[lab] = dict(fold_t95=tint(fm), fold_t90=tint(fm, 0.90), units_t95_naive=tint(list(units.values())),
                      fold_means=[float(x) for x in fm], units_pos=int(sum(v > 0 for v in units.values())))
    res[nm] = r
json.dump(res, open(f'{OUT}/withinkc_cf.json', 'w'), indent=1)
for k, v in res.items():
    print(k, {lab: (round(x['fold_t95']['mean'], 4), round(x['fold_t95']['lo'], 4), round(x['fold_t95']['hi'], 4), 'naive', round(x['units_t95_naive']['lo'], 4), round(x['units_t95_naive']['hi'], 4)) for lab, x in v.items()})
