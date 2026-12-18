"""Release 10.0.0: statistics without training for the seventh UMUAI version (fourth revision).

Reviewer comment M1 (V6 report): the edge terms were read through their minimum detectable effect. This script reads them
through the observed intervals instead.
For every term listed in TERMS (10% of the training learners, update budget, first attempts and all predictions):
  * the 95% and 90% intervals of three methods: mixed model (random intercept per corpus), t over corpus means,
    corpus-clustered bootstrap (10,000 draws, corpora then units within corpora);
  * the largest 95% upper bound of the three methods (the effect the data exclude by the most conservative method);
  * two one-sided tests (TOST) at the bounds 0.001, 0.002 and 0.003: equivalence when the 90% interval of a method lies
    inside the bounds; the verdict is stated for each method and for all three together;
  * the t-based MDE, as before.
The bootstrap is the one of r22_stats.py (10,000 draws, seed 0), so the primary interval is +0.0020 to +0.0069.
Output: results_r24/stats_r24.json
"""
import os, sys, json, numpy as np, pandas as pd
from scipy.stats import t as tdist, norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r14_common as C
from r22_stats import CORP, SMALL, U32, tmde
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r24'; os.makedirs(OUT, exist_ok=True)
B = 10000
TERMS = (('E edges: support_emb - dp_emb', 'support_emb', 'dp_emb'), ('E total: support_emb - empty', 'support_emb', 'empty'),
         ('both total: support - empty', 'support', 'empty'), ('E degrees: dp_emb - er_emb', 'dp_emb', 'er_emb'),
         ('E KC input: er_emb - uniform_emb', 'er_emb', 'uniform_emb'), ('E maps: uniform_emb - empty', 'uniform_emb', 'empty'),
         ('state edges: st_support - st_dp', 'st_support', 'st_dp'), ('state total: st_support - st_empty', 'st_support', 'st_empty'),
         ('state ER: st_er - st_empty', 'st_er', 'st_empty'))


def boot_dist(df, seed=0):
    rng = np.random.default_rng(seed); cs = df.data.unique(); g = {c: df[df.data == c].d.values for c in cs}; out = []
    for _ in range(B):
        pick = rng.choice(cs, len(cs)); out.append(np.mean([g[c][rng.integers(0, len(g[c]), len(g[c]))].mean() for c in pick]))
    return np.asarray(out)


def intervals(rows):
    df = pd.DataFrame(rows); cm = df.groupby('data').d.mean(); n = cm.size; m = float(cm.mean())
    mx = C.mixed(df); se_t = float(cm.std(ddof=1) / np.sqrt(n)); bd = boot_dist(df)
    z95, z90 = norm.ppf(.975), norm.ppf(.95); t95, t90 = tdist.ppf(.975, n - 1), tdist.ppf(.95, n - 1)
    I = {'mixed': dict(est=mx['est'], ci95=[mx['est'] - z95 * mx['se'], mx['est'] + z95 * mx['se']],
                       ci90=[mx['est'] - z90 * mx['se'], mx['est'] + z90 * mx['se']]),
         't': dict(est=m, ci95=[m - t95 * se_t, m + t95 * se_t], ci90=[m - t90 * se_t, m + t90 * se_t]),
         'boot': dict(est=m, ci95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                      ci90=[float(np.percentile(bd, 5)), float(np.percentile(bd, 95))])}
    tost = {}
    for d in (0.001, 0.002, 0.003):
        per = {k: bool(v['ci90'][0] > -d and v['ci90'][1] < d) for k, v in I.items()}
        tost[f'{d:.3f}'] = dict(per_method=per, all=all(per.values()))
    return dict(units=int(len(df)), corpora=int(n), mean=m, pos=int((cm > 0).sum()), per_corpus=cm.to_dict(),
                intervals=I, max_upper95=max(v['ci95'][1] for v in I.values()), min_lower95=min(v['ci95'][0] for v in I.values()),
                max_upper90=max(v['ci90'][1] for v in I.values()), tost=tost, mde_t=tmde(mx['se'], n))


def main():
    ARCH, N13, REF = C.reference_runs(); L = C.ladder_runs(); R = dict(REF); R.update({k: v for k, v in L.items() if k not in R})
    out = {}
    for name, a, b in TERMS:
        for col in ('test_auc_first', 'test_auc'):
            rows = C.pairs(R, U32, a, b, col=col)
            if len(rows) >= 10: out[f'{name} | {col}'] = intervals(rows)
    json.dump(out, open(f'{OUT}/stats_r24.json', 'w'), indent=1)
    for k, v in out.items():
        I = v['intervals']
        print(f"{k:55s} n={v['units']:2d} mean={v['mean']:+.4f} " + ' '.join(f"{m}95=[{I[m]['ci95'][0]:+.4f},{I[m]['ci95'][1]:+.4f}] 90=[{I[m]['ci90'][0]:+.4f},{I[m]['ci90'][1]:+.4f}]" for m in I)
              + f" maxU95={v['max_upper95']:+.4f} TOST003={v['tost']['0.003']['all']} TOST002={v['tost']['0.002']['all']} MDE={v['mde_t']:.4f}")


if __name__ == '__main__': main()
