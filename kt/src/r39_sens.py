"""Release 39.0.0 (pre-submission review, M5b): d80 of the crediting criterion on three training subsamples of each
simulated world, with the calibration of r33_sensitivity.py applied unchanged to the probe and anchored-model contrasts
(GKT is not trained on the extra subsamples). For each world and rule: d80 per subsample, d80 pooled over the contrasts of
all subsamples, its interval from 2,000 resamples of the contrasts within subsamples, and the range over subsamples; and the
key true effects of Table 4 per subsample.
Input: results_r39/simdec_<world>_s<sub>.json (r39_simsub.py)   Output: results_r39/sensitivity_subsamples.json"""
import json, os, numpy as np
from scipy.stats import norm
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r39'
FAMS = ('probe', 'anchored'); JUDGES = ('papfa_0', 'papfa_1', 'neural'); DG = np.linspace(0, 20, 2001)


def rows_of(D, rule):
    rows = []
    for fam in FAMS:
        for c, e in D['judges']['true'][rule]['families'][fam]['effects'].items():
            r = dict(family=fam, contrast=c, true=e['in_seed_sd'], true_hw=(e['sd_hi'] - e['sd_lo']) / 2)
            for j in JUDGES:
                ej = D['judges'][j][rule]['families'][fam]['effects'][c]; r[j] = ej['in_seed_sd']; r[j + '_hw'] = (ej['sd_hi'] - ej['sd_lo']) / 2
            rows.append(r)
    return rows


def d80(rows):
    zt = np.array([r['true'] for r in rows]); P = {}
    for j in JUDGES:
        zj = np.array([r[j] for r in rows]); b1, b0 = np.polyfit(zt, zj, 1); s = float(np.std(zj - (b0 + b1 * zt), ddof=2))
        se = float(np.median([r[j + '_hw'] for r in rows]) / 1.96); P[j] = 1 - norm.cdf((1.96 * se - b0 - b1 * DG) / max(s, 1e-9))
    res = {}
    for lj in ('papfa_0', 'papfa_1'):
        Pb = P[lj] * P['neural']; res[lj] = float(DG[np.argmax(Pb >= 0.8)]) if (Pb >= 0.8).any() else None
    return res


out = {}; rng = np.random.default_rng(39)
for w in ('sim_dbe_mix', 'sim_pfa_mix'):
    Ds = {s: json.load(open(f'{OUT}/simdec_{w}_s{s}.json')) for s in (0, 1, 2)}; out[w] = {}
    for rule in ('gain', 'target'):
        R = {'per_subsample': {}, 'key_true_effects': {}}; allrows = {}
        for s, D in Ds.items():
            rows = rows_of(D, rule); allrows[s] = rows; R['per_subsample'][str(s)] = d80(rows)
            T = D['judges']['true'][rule]['families']
            R['key_true_effects'][str(s)] = {f'{fam}: {c}': dict(rel=T[fam]['effects'][c].get('relative'), sd=T[fam]['effects'][c]['in_seed_sd'],
                                                                 lo=T[fam]['effects'][c]['sd_lo'], hi=T[fam]['effects'][c]['sd_hi'])
                                             for fam in FAMS for c in T[fam]['effects']
                                             if c in ('gate G* - none (control)', 'gate G* - roots (control)', 'gate G* - DP(G*) (control)', 'input G* - empty')}
        pooled = [r for s in allrows for r in allrows[s]]; R['pooled'] = d80(pooled); R['n_contrasts'] = len(pooled)
        boots = {lj: [] for lj in ('papfa_0', 'papfa_1')}
        for _ in range(2000):
            bs = [allrows[s][i] for s in allrows for i in rng.integers(0, len(allrows[s]), len(allrows[s]))]
            d = d80(bs)
            for lj in boots: boots[lj].append(np.inf if d[lj] is None else d[lj])
        R['pooled_ci'] = {lj: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for lj, v in boots.items()}
        R['pooled_share_none'] = {lj: float(np.mean(np.isinf(v))) for lj, v in boots.items()}
        out[w][rule] = R
        print(w, rule, 'per subsample', R['per_subsample'], 'pooled', R['pooled'], 'CI', R['pooled_ci'], 'none', R['pooled_share_none'])
json.dump(out, open(f'{OUT}/sensitivity_subsamples.json', 'w'), indent=1, default=lambda x: None if x == np.inf else x)
