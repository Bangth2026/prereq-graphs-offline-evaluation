"""Release 39.0.5: do real students do better on a KC when they have passed its prerequisites on the published map?
An observational check on Junyi's real outcomes, with the null-graph logic of the audit (no learner model, no judge).

For every student's first attempt at a KC that has at least one prerequisite on the graph, 'passed' = every prerequisite
was answered correctly on its last two attempts before (the passed-gate criterion of Section 3.5). Outcome: the first
attempt is correct. Estimate: linear probability model with student and KC fixed effects and log(1 + prior attempts),
by alternating projections; 95% intervals from a cluster bootstrap over students (200 draws).
The same estimate is computed for the published map and for 20 degree-preserving rewirings of it (r5_controls.rewire),
each restricted to KCs that have a prerequisite in that graph. The edge-specific part is the map's estimate minus the
mean of the rewirings', with an interval that combines the bootstrap and the spread of the rewirings.
Students chose much of what they practised, so passed and unpassed attempts differ in more than prerequisites; the
fixed effects remove stable differences between students and KCs, and the rewirings remove what any graph with the
same degrees would show (for example, that students who have passed more KCs are further along).
Usage: python r39_outcome.py [corpus=junyi]   Output: results_r39/outcome_<corpus>.json"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load, rewire
import r14_controls as R14
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r39'
corpus = sys.argv[1] if len(sys.argv) > 1 else 'junyi'; NR = 20; NB = 200
df = load(corpus, 1.0, 0); K = int(df.kc.max()) + 1
A = R14.junyi_map(R14.kc_names(df, K)) > 0; np.fill_diagonal(A, False)
graphs = {'map': A}
for s in range(NR): graphs[f'dp{s}'] = rewire(A.astype(np.float32), seed=5000 + s)[0] > 0
PRE = {g: [np.flatnonzero(G[:, b]) for b in range(K)] for g, G in graphs.items()}
df = df.sort_values(['user', 'order'], kind='stable')
rows = []   # user, kc, correct, prior attempts, passed per graph (or -1 if no prerequisite)
for u, g in df.groupby('user', sort=False):
    last2 = np.zeros((K, 2), np.int8); n = np.zeros(K, np.int32); seen = np.zeros(K, bool); t = 0
    for k, y in zip(g.kc.to_numpy(), g.correct.to_numpy()):
        if not seen[k]:
            passed = n >= 2
            ok = passed & (last2[:, 0] == 1) & (last2[:, 1] == 1)
            st = [(-1 if len(PRE[gn][k]) == 0 else int(ok[PRE[gn][k]].all())) for gn in graphs]
            rows.append((u, k, int(y), t, *st)); seen[k] = True
        last2[k, 0] = last2[k, 1]; last2[k, 1] = y; n[k] += 1; t += 1
cols = ['user', 'kc', 'y', 't'] + list(graphs)
D = pd.DataFrame(rows, columns=cols); D['lt'] = np.log1p(D.t)
print('first attempts', len(D), 'students', D.user.nunique(), flush=True)


def fe_beta(d, xcol, w=None):
    """Weighted OLS of y on x and log(1+t), with user and kc fixed effects (alternating projections).
    A cluster-bootstrap draw is the same regression with each student weighted by how often it was drawn."""
    Y = d[['y', xcol, 'lt']].to_numpy(float); u = pd.factorize(d.user)[0]; k = pd.factorize(d.kc)[0]
    w = np.ones(len(d)) if w is None else w
    keep = w > 0; Y, u, k, w = Y[keep], u[keep], k[keep], w[keep]
    wu, wk = np.bincount(u, w), np.bincount(k, w); wu[wu == 0] = 1; wk[wk == 0] = 1
    for _ in range(50):
        Y -= (np.stack([np.bincount(u, w * Y[:, j]) for j in range(3)], 1) / wu[:, None])[u]
        Y -= (np.stack([np.bincount(k, w * Y[:, j]) for j in range(3)], 1) / wk[:, None])[k]
    X = Y[:, 1:] * np.sqrt(w)[:, None]; b = np.linalg.lstsq(X, Y[:, 0] * np.sqrt(w), rcond=None)[0]; return float(b[0])


est, share = {}, {}
for gn in graphs:
    d = D[D[gn] >= 0]; est[gn] = fe_beta(d, gn); share[gn] = (float(d[gn].mean()), int(len(d)))
users, uidx = np.unique(D.user.to_numpy(), return_inverse=True); rng = np.random.default_rng(39)
boot = {gn: [] for gn in ('map', 'dp0', 'dp1', 'dp2')}
for bi in range(NB):
    mult = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users)).astype(float)
    for gn in boot:
        m = (D[gn] >= 0).to_numpy(); boot[gn].append(fe_beta(D[m], gn, mult[uidx[m]]))
    if bi % 20 == 0: print('boot', bi, flush=True)
dps = np.array([est[f'dp{s}'] for s in range(NR)])
bm = np.array(boot['map']); bd = np.mean([boot[f'dp{s}'] for s in range(3)], 0)
edge = est['map'] - dps.mean()
edge_sd = np.sqrt(np.var(bm - bd, ddof=1) + np.var(dps, ddof=1) * (1 + 1 / NR))
res = dict(corpus=corpus, first_attempts=int(len(D)), students=int(D.user.nunique()),
           map=dict(beta=est['map'], ci=list(map(float, np.quantile(bm, [.025, .975]))), share_passed=share['map'][0], n=share['map'][1]),
           rewired=dict(mean=float(dps.mean()), min=float(dps.min()), max=float(dps.max()), sd=float(dps.std(ddof=1)),
                        share_passed=float(np.mean([share[f'dp{s}'][0] for s in range(NR)]))),
           edge=dict(diff=float(edge), ci=[float(edge - 1.96 * edge_sd), float(edge + 1.96 * edge_sd)]),
           raw=dict(passed=float(D[D['map'] == 1].y.mean()), not_passed=float(D[D['map'] == 0].y.mean())))
json.dump(res, open(f'{OUT}/outcome_{corpus}.json', 'w'), indent=1); print(json.dumps(res, indent=1))
