"""Release 19.0.0 (reviewer report on V8, M1.2): sensitivity of the crediting criterion of the decision ladder (an effect is
credited only if its 95% interval excludes zero in the same direction under a logistic judge AND under the neural judge).
In each simulated world and rule, every contrast of the positive control (9 per decision-model family: probe, anchored, and in
sim_pfa_mix GKT) is expressed in seed SDs under the truth (z_T) and under each judge (z_J). Calibration of a judge: least-squares
line z_J = b0 + b1 z_T over the contrasts, residual SD s (which contains the judge's sampling noise and its misranking).
A judge resolves a true effect of d truth seed SDs in the right direction with probability
    P_J(d) = 1 - Phi((1.96 se_J - b0 - b1 d) / s),       se_J = median over contrasts of the interval half-width / 1.96,
and the criterion with probability P_L(d) P_N(d) (judges treated as independent given the effect). d80: smallest d in
[0, 20] with P >= 0.8 ('none' if never). The truth itself: resolved when d > 1.96 se_T.
Output: results_r33/sensitivity.json"""
import json, os, numpy as np
from scipy.stats import norm
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt')
W = {'sim_pfa_mix': [f'{ROOT}/results_r31/simdec_pfa.json', f'{ROOT}/results_r32/simdec_gkt_sim_pfa_mix.json'], 'sim_dbe_mix': [f'{ROOT}/results_r30/simdec.json']}
out = {}
for w, paths in W.items():
    out[w] = {}
    for rule in ('gain', 'target'):
        rows = []
        for p in paths:
            D = json.load(open(p)); fams = list(D['judges']['true'][rule]['families'])
            for fam in fams:
                if any(r['family'] == fam for r in rows): continue
                for c, e in D['judges']['true'][rule]['families'][fam]['effects'].items():
                    row = dict(family=fam, contrast=c, true=e['in_seed_sd'], true_hw=(e['sd_hi'] - e['sd_lo']) / 2)
                    for j in ('papfa_0', 'papfa_1', 'neural'):
                        ej = D['judges'][j][rule]['families'][fam]['effects'][c]; row[j] = ej['in_seed_sd']; row[j + '_hw'] = (ej['sd_hi'] - ej['sd_lo']) / 2
                    rows.append(row)
        zt = np.array([r['true'] for r in rows]); R = dict(n_contrasts=len(rows), truth_se=float(np.median([r['true_hw'] for r in rows]) / 1.96))
        R['truth_d_resolved'] = 1.96 * R['truth_se']
        dgrid = np.linspace(0, 20, 2001); PJ = {}
        for j in ('papfa_0', 'papfa_1', 'neural'):
            zj = np.array([r[j] for r in rows]); b1, b0 = np.polyfit(zt, zj, 1); s = float(np.std(zj - (b0 + b1 * zt), ddof=2))
            se = float(np.median([r[j + '_hw'] for r in rows]) / 1.96)
            PJ[j] = 1 - norm.cdf((1.96 * se - b0 - b1 * dgrid) / s)
            R[j] = dict(b0=float(b0), b1=float(b1), resid_sd=s, se=se, corr=float(np.corrcoef(zt, zj)[0, 1]),
                        d80=float(dgrid[np.argmax(PJ[j] >= 0.8)]) if (PJ[j] >= 0.8).any() else None,
                        p_at={str(d): float(PJ[j][np.argmin(np.abs(dgrid - d))]) for d in (1, 2, 3, 5)})
        for lj in ('papfa_0', 'papfa_1'):
            Pb = PJ[lj] * PJ['neural']
            R[f'both_{lj}_neural'] = dict(d80=float(dgrid[np.argmax(Pb >= 0.8)]) if (Pb >= 0.8).any() else None, max_p=float(Pb.max()),
                                          p_at={str(d): float(Pb[np.argmin(np.abs(dgrid - d))]) for d in (1, 2, 3, 5)})
        out[w][rule] = R; out[w][rule]['rows'] = rows
        print(w, rule, R['n_contrasts'], 'truth resolves >', round(R['truth_d_resolved'], 2),
              {j: (round(R[j]['b1'], 2), round(R[j]['resid_sd'], 2), round(R[j]['corr'], 2), R[j]['d80']) for j in ('papfa_0', 'papfa_1', 'neural')},
              {k: (R[k]['d80'], round(R[k]['max_p'], 2), {d: round(v, 2) for d, v in R[k]['p_at'].items()}) for k in ('both_papfa_0_neural', 'both_papfa_1_neural')})
os.makedirs(f'{ROOT}/results_r33', exist_ok=True); json.dump(out, open(f'{ROOT}/results_r33/sensitivity.json', 'w'), indent=1)
