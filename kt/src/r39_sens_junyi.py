"""Release 39.0.0 (pre-submission review, M5a): d80 of the crediting rule in the all-or-none world of Junyi's size
(sim_junyi_mix: the Junyi map, 693 KCs; training subsample 0; probe and anchored model; GKT not trained), with the
calibration of r33_sensitivity.py / r39_sens.py and a 95% interval from 2,000 resamples of the contrasts.
Input: results_r39/simdec_sim_junyi_mix_s0.json   Output: results_r39/sensitivity_junyi_world.json"""
import json, os, numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r39_sens.py')).read(); exec(src[:src.index('out = {}; rng')])
D = json.load(open(f'{OUT}/simdec_sim_junyi_mix_s0.json')); rng = np.random.default_rng(39); res = {}
for rule in ('gain', 'target'):
    rows = rows_of(D, rule); d = d80(rows); B = {lj: [] for lj in ('papfa_0', 'papfa_1')}
    for _ in range(2000):
        x = d80([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        for lj in B: B[lj].append(np.inf if x[lj] is None else x[lj])
    res[rule] = dict(n_contrasts=len(rows), d80=d, ci={lj: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for lj, v in B.items()},
                     share_none={lj: float(np.mean(np.isinf(v))) for lj, v in B.items()}, rows=rows)
    print(rule, d, res[rule]['ci'], res[rule]['share_none'])
json.dump(res, open(f'{OUT}/sensitivity_junyi_world.json', 'w'), indent=1)
