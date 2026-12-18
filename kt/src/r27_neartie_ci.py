"""Release 13.0.0 (reviewer report on V1, minor 13): intervals for the near-tie agreement of results_r26/neartie.json:
t intervals over the ten corpora of the in-band share, of the uniform-candidate share and of their difference.
Output: results_r27/neartie_ci.json"""
import os, json, numpy as np
from scipy.stats import t as tdist
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(f'{REPO}/results_r26/neartie.json')); C = [c for c in d if not c.startswith('_')]
def ti(v):
    v = np.asarray(v); se = v.std(ddof=1) / np.sqrt(len(v)); q = tdist.ppf(0.975, len(v) - 1)
    return dict(mean=float(v.mean()), lo=float(v.mean() - q * se), hi=float(v.mean() + q * se), n=len(v))
out = {}
for k in d[C[0]]:
    a = [d[c][k]['in_band'] for c in C]; b = [d[c][k]['chance_in_band'] for c in C]
    out[k] = dict(in_band=ti(a), chance=ti(b), difference=ti(np.subtract(a, b)), same=ti([d[c][k]['same'] for c in C]))
json.dump(out, open(f'{REPO}/results_r27/neartie_ci.json', 'w'), indent=1)
for k, v in out.items(): print(k, {m: (round(x['mean'], 3), round(x['lo'], 3), round(x['hi'], 3)) for m, x in v.items()})
