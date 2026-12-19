"""Release 39.0.3: uncertainty of the design analysis (r39_design.py) that comes from estimating the seed variance
component from three (probe) or five (anchored) training seeds per arm.

For every contrast in results_r39/design.json, the seed component of each arm is treated as sigma_seed^2 * chi2(df)/df
with df = seeds - 1 (for gate contrasts, the seed component of the paired difference). We report
  (a) per contrast: the 95% interval of 'seeds needed' and of the fixed share from the chi-square bounds of the seed
      component (each arm's component scaled by the same quantile, so the interval is conservative);
  (b) over contrasts: 2,000 parametric draws of every seed component, recomputing the median fixed share of input
      and gate contrasts and the median seeds needed for input contrasts, with 95% percentile intervals.
The learner and interaction components are kept at their estimates (they rest on 400 learners).
Output: results_r39/design_ci.json; printed table."""
import os, json, numpy as np
from scipy.stats import chi2, norm
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r39'
Z = norm.ppf(0.975) + norm.ppf(0.80)
D = json.load(open(f'{OUT}/design.json'))
rng = np.random.default_rng(39)


def stats(v, sa, sb):
    n0, ns, ia, ib, sL, eff = v['N0'], v['seeds_now'], *v['int_var'], v['v_learner'], abs(v['effect'])
    var_now = sL / n0 + (sa + sb + (ia + ib) / n0) / ns
    share = ((sa + sb) / ns) / var_now if var_now > 0 else np.nan
    room = (eff / Z) ** 2 - sL / n0          # variance left for the seed terms at the current learners
    num = sa + sb + (ia + ib) / n0
    need = np.inf if room <= 0 else max(2, int(np.ceil(num / room)))
    return share, need


per, keys = {}, list(D)
for k, v in D.items():
    ns = v['seeds_now']; df = ns - 1
    sa, sb = v['seed_var']
    lo_s, hi_s = df / chi2.ppf(0.975, df), df / chi2.ppf(0.025, df)   # multipliers of the variance estimate
    s0, n0_ = stats(v, sa, sb); slo, nlo = stats(v, sa * lo_s, sb * lo_s); shi, nhi = stats(v, sa * hi_s, sb * hi_s)
    per[k] = dict(df=df, share=s0, share_ci=[slo, shi], seeds_needed=n0_, seeds_needed_ci=[nlo, nhi],
                  variance_multiplier_ci=[lo_s, hi_s])

inp = [k for k in keys if '|input' in k]; gat = [k for k in keys if '|gate' in k]
draws = {'median_share_input': [], 'median_share_gate': [], 'median_seeds_input': [], 'share_input_gt_gate': []}
for _ in range(2000):
    sh, nd = {}, {}
    for k in keys:
        v = D[k]; df = v['seeds_now'] - 1
        sa, sb = [s * chi2.rvs(df, random_state=rng) / df for s in v['seed_var']]
        sh[k], nd[k] = stats(v, sa, sb)
    mi, mg = np.nanmedian([sh[k] for k in inp]), np.nanmedian([sh[k] for k in gat])
    draws['median_share_input'].append(mi); draws['median_share_gate'].append(mg)
    draws['median_seeds_input'].append(float(np.median([nd[k] for k in inp])))
    draws['share_input_gt_gate'].append(float(mi > mg))
summ = {}
for k, x in draws.items():
    x = np.array(x, float)
    summ[k] = float(x.mean()) if k == 'share_input_gt_gate' else [float(np.median(x)), *map(float, np.nanpercentile(x, [2.5, 97.5]))]
json.dump({'per_contrast': {k: {a: (b if not isinstance(b, float) or np.isfinite(b) else None) for a, b in v.items()} for k, v in per.items()},
           'over_contrasts': summ}, open(f'{OUT}/design_ci.json', 'w'), indent=1, default=lambda o: None if o == np.inf else o)
print(f"{'contrast':58s} {'df':>3s} {'seeds needed [95%]':>24s} {'fixed share [95%]':>22s}")
for k in inp:
    p = per[k]; f = lambda x: 'inf' if x == np.inf else str(x)
    print(f"{k:58s} {p['df']:3d} {f(p['seeds_needed']):>6s} [{f(p['seeds_needed_ci'][0])}, {f(p['seeds_needed_ci'][1])}]".ljust(95)
          + f"{p['share']:.2f} [{p['share_ci'][0]:.2f}, {p['share_ci'][1]:.2f}]")
print('over contrasts:', json.dumps(summ))
