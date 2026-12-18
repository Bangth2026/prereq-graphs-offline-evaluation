"""Release 39.0.0 (pre-submission review, minor point on tau): the crediting rule of r38_ce.py applied to the decision
ladders of Junyi and DBE-KT22 (subsamples 0 and 1) re-run with the target rule at tau = 0.55 and 0.75 (r39_tau.py), next to
the archived tau = 0.65 (results_r33). Benjamini-Hochberg is applied within each analysis and tau over all offline cells.
Output: results_r39/tau_summary.json (credited contrasts per analysis and tau; target-rule effects of every family)"""
import os, json, numpy as np
from scipy.stats import norm
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGISTIC = ('papfa_0', 'papfa_1', 'papfa_6', 'papfaout_0', 'papfaout_1', 'papfaout_6')
def pval(e):
    se = (e['sd_hi'] - e['sd_lo']) / (2 * 1.96); return 2 * (1 - norm.cdf(abs(e['in_seed_sd']) / se)) if se > 0 else 1.0
def bh(ps, q=0.05):
    ps = np.asarray(ps); m = len(ps); o = np.argsort(ps); ok = ps[o] <= q * np.arange(1, m + 1) / m
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0; f = np.zeros(m, bool); f[o[:k]] = True; return f
out = {}
for c in ('junyi', 'dbe_kt22'):
    for s in (0, 1):
        for tau, p in (('0.55', f'{REPO}/results_r39/ladder_tau0.55_{c}_s{s}.json'), ('0.65', f'{REPO}/results_r33/ladder_{c}_s{s}.json'), ('0.75', f'{REPO}/results_r39/ladder_tau0.75_{c}_s{s}.json')):
            J = json.load(open(p))['judges']; cells = []
            for jn, jd in J.items():
                for rule, rd in jd.items():
                    for fam, fd in rd['families'].items():
                        for con, e in fd['effects'].items():
                            cells.append(dict(judge=jn, kind='logistic' if jn in LOGISTIC else 'neural', rule=rule, family=fam, contrast=con,
                                              relative=e['relative'], seed_sd=e['in_seed_sd'], p=pval(e)))
            for r, f in zip(cells, bh([r['p'] for r in cells])): r['bh'] = bool(f)
            key = lambda r: (r['rule'], r['family'], r['contrast']); cred = []
            for k in sorted({key(r) for r in cells}):
                same = [x for x in cells if key(x) == k]
                has = lambda kind, sg: any(x['kind'] == kind and x['bh'] and np.sign(x['seed_sd']) == sg for x in same)
                for sg in (1, -1):
                    if has('logistic', sg) and has('neural', sg) and not has('logistic', -sg) and not has('neural', -sg):
                        cred.append(dict(rule=k[0], family=k[1], contrast=k[2], direction='worse' if sg > 0 else 'better'))
            out[f'{c}_s{s}|tau{tau}'] = dict(cells=len(cells), survive_bh=int(sum(r['bh'] for r in cells)), credited=cred)
            print(c, s, tau, len(cells), sum(r['bh'] for r in cells), [(x['rule'], x['family'], x['contrast'], x['direction']) for x in cred])
json.dump(out, open(f'{REPO}/results_r39/tau_summary.json', 'w'), indent=1)
