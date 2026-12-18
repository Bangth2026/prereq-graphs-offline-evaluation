"""Release 39.0.0 (pre-submission review, minor point on multi-KC questions): the replicated gain of the support graph over
the empty graph on XES3G5M (first attempts, 10%, five subsamples) under three representations of multi-KC answers:
first KC only (replication corpus, runs_r14), multi-KC answers dropped (runs_r19, xes3g5m1), every answer duplicated once per
KC (runs_r39/xes, xes3g5md, prep_r39_xes.py). Reproduction: runs_r39/xes_repro (xes3g5m rebuilt from the CSV release).
Output: results_r39/xes_multikc.json"""
import os, json, glob, numpy as np
from scipy import stats
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt')
SETS = {'first KC (replication)': ('runs_r14', 'xes3g5m'), 'multi-KC dropped': ('runs_r19', 'xes3g5m1'), 'duplicated per KC': ('runs_r39/xes', 'xes3g5md')}
out = {}
for lab, (d, c) in SETS.items():
    diffs = {}
    for s in range(5):
        f = lambda cond: next((p for p in (f'{ROOT}/{dd}/{c}__f10__s{s}__{cond}__steps.json' for dd in (d, 'runs_r24')) if os.path.exists(p)), '')
        if os.path.exists(f('support')) and os.path.exists(f('empty')):
            diffs[s] = json.load(open(f('support')))['test_auc_first'] - json.load(open(f('empty')))['test_auc_first']
    x = np.array(list(diffs.values())); m = float(x.mean())
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None
    out[lab] = dict(per_subsample=diffs, mean=m, lo=None if h is None else m - h, hi=None if h is None else m + h, n=len(x), positive=int((x > 0).sum()))
    print(lab, {k: round(v, 4) for k, v in diffs.items()}, round(m, 4), out[lab]['lo'], out[lab]['hi'])
r = json.load(open(f'{ROOT}/runs_r39/xes_repro/xes3g5m__f10__s0__support__steps.json'))['test_auc_first']
a = json.load(open(f'{ROOT}/runs_r14/xes3g5m__f10__s0__support__steps.json'))['test_auc_first']
out['reproduction'] = dict(rebuilt=r, archived=a); print('repro', r, a)
json.dump(out, open(f'{ROOT}/results_r39/xes_multikc.json', 'w'), indent=1)
