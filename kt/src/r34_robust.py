"""Release 20: uncertainty and validity checks for the randomised-order analyses.
(1) Poisson bootstrap over students (a student who works in several sets keeps one weight per replicate) for the pooled
    order effect, the forward-minus-unlinked contrast and the edge term against degree-preserving rewirings;
(2) leave-one-set-out range of the pooled effect;
(3) split-half test of the logistic judges: the implied order effect of each pair is computed on one half of the
    students and the causal effect on the other half, so that the two share no sampling noise; the causal split-half
    correlation gives the reliability against which the judge correlation is read.
Usage: python r34_robust.py a09|a12"""
import sys, os, json, itertools, numpy as np, pandas as pd, networkx as nx, hashlib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r34'
tag = sys.argv[1]; B = 300
F = pd.read_parquet(f'{OUT}/firsts_pred_{tag}.parquet'); F['skill_id'] = F['skill_id'].astype(str)
pre = {b: set(a) for b, a in json.load(open(f'{OUT}/graph_{tag}_s10.json')).items()}
users = F.user_id.unique(); uix = {u: i for i, u in enumerate(users)}
half = np.array([int(hashlib.md5(str(u).encode()).hexdigest(), 16) % 2 for u in users])
obs = []; pairs = []
for sid, g in F.groupby('sequence_id'):
    if g.user_id.nunique() < 60 or g.skill_id.nunique() < 2: continue
    P = g.pivot_table(index='user_id', columns='skill_id', values='pos')
    Y = {c: g.pivot_table(index='user_id', columns='skill_id', values=c) for c in ('correct', 'p1')}
    for a, b in itertools.permutations(P.columns, 2):
        m = P[a].notna() & P[b].notna()
        if m.sum() < 40: continue
        pid = len(pairs); pairs.append((sid, a, b))
        u = np.array([uix[x] for x in P.index[m]]); bef = (P.loc[m, a] < P.loc[m, b]).values.astype(int)
        obs.append(pd.DataFrame(dict(pid=pid, u=u, bef=bef, k=P.loc[m, b].values.astype(int), y=Y['correct'].loc[m, b].values, p=Y['p1'].loc[m, b].values)))
O = pd.concat(obs, ignore_index=True); PR = pd.DataFrame(pairs, columns=['set', 'a', 'b']); nP = len(PR)
O['cell'] = O.pid * 1000 + O.k  # stratum id
cells, cinv = np.unique(O.cell.values, return_inverse=True); cpid = cells // 1000
def pair_effects(wu, col='y', sel=None):
    w = wu[O.u.values] * (1.0 if sel is None else sel); y = O[col].values; b1 = O.bef.values == 1
    n1 = np.bincount(cinv, w * b1, len(cells)); n0 = np.bincount(cinv, w * ~b1, len(cells))
    s1 = np.bincount(cinv, w * b1 * y, len(cells)); s0 = np.bincount(cinv, w * ~b1 * y, len(cells))
    ok = (n1 >= 2) & (n0 >= 2); wk = np.where(ok, n1 * n0 / np.maximum(n1 + n0, 1e-9), 0.0)
    d = np.where(ok, s1 / np.maximum(n1, 1e-9) - s0 / np.maximum(n0, 1e-9), 0.0)
    num = np.bincount(cpid, wk * d, nP); den = np.bincount(cpid, wk, nP)
    return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan), den
eff0, den0 = pair_effects(np.ones(len(users)))
ok = den0 > 0; W = np.where(ok, den0, 0.0)                     # fixed pooling weights (effective sample size per pair)
E = set((a, b) for b, A in pre.items() for a in A)
fw = np.array([(a, b) in E for a, b in zip(PR.a, PR.b)]); bk = np.array([(b, a) in E for a, b in zip(PR.a, PR.b)]); un = ~fw & ~bk
G = nx.DiGraph(list(E)); rng = np.random.default_rng(0); RW = []
for r in range(100):
    H = nx.directed_edge_swap(G.copy(), nswap=4 * G.number_of_edges(), max_tries=100 * G.number_of_edges(), seed=int(rng.integers(1e9)))
    EH = set(H.edges()); RW.append(np.array([(a, b) in EH for a, b in zip(PR.a, PR.b)]))
RW = np.array(RW)
def stats(e):
    e = np.where(np.isnan(e), 0.0, e); wm = lambda m: (W[m] * e[m]).sum() / W[m].sum()
    null = np.mean([wm(rw) for rw in RW if rw.any()])
    return dict(pooled=wm(ok), forward=wm(fw & ok), unlinked=wm(un & ok), fmu=wm(fw & ok) - wm(un & ok), edge_term=wm(fw & ok) - null)
est = stats(eff0); boot = []
for r in range(B):
    boot.append(stats(pair_effects(rng.poisson(1.0, len(users)).astype(float))[0]))
res = dict(tag=tag, pairs=int(ok.sum()), n_forward=int((fw & ok).sum()), students=int(len(users)))
for k in est: res[k] = [round(est[k], 4), round(float(np.percentile([b[k] for b in boot], 2.5)), 4), round(float(np.percentile([b[k] for b in boot], 97.5)), 4)]
# leave-one-set-out
loso = []
for s_ in PR.set.unique():
    m = ok & (PR.set.values != s_); loso.append((W[m] * eff0[m]).sum() / W[m].sum())
res['pooled_loso_range'] = [round(min(loso), 4), round(max(loso), 4)]
# split-half judge test
h1, h2 = (half == 0).astype(float), (half == 1).astype(float)
c1, d1 = pair_effects(h1, 'y'); c2, d2 = pair_effects(h2, 'y'); j1, _ = pair_effects(h1, 'p'); j2, _ = pair_effects(h2, 'p')
m = ~np.isnan(c1) & ~np.isnan(c2) & ~np.isnan(j1) & ~np.isnan(j2) & (d1 > 0) & (d2 > 0)
def wcorr(x, y, w): x = x - np.average(x, weights=w); y = y - np.average(y, weights=w); return float(np.sum(w * x * y) / np.sqrt(np.sum(w * x * x) * np.sum(w * y * y)))
ww = np.sqrt(d1 * d2)[m]
res['causal_split_half_r'] = round(wcorr(c1[m], c2[m], ww), 3)
res['judge_vs_causal_crosshalf_r'] = round((wcorr(j1[m], c2[m], ww) + wcorr(j2[m], c1[m], ww)) / 2, 3)
res['judge_vs_causal_samehalf_r'] = round((wcorr(j1[m], c1[m], ww) + wcorr(j2[m], c2[m], ww)) / 2, 3)
res['judge_split_half_r'] = round(wcorr(j1[m], j2[m], ww), 3)
res['slope_causal_on_judge_crosshalf'] = round(float((np.polyfit(j1[m], c2[m], 1, w=np.sqrt(ww))[0] + np.polyfit(j2[m], c1[m], 1, w=np.sqrt(ww))[0]) / 2), 3)
json.dump(res, open(f'{OUT}/robust_{tag}.json', 'w'), indent=1); print(json.dumps(res))
