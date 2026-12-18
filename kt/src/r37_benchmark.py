"""Release 23: decision benchmark. Every auditor (co-occurrence, unstratified gap, stratified dependence, dependence +
sequence null, dependence + sign-flip orientation, full GraphAudit) is applied to the same labelled cases:
  - 20 graphs of the simulated online study (label: gating with the graph raised learning, 95% interval above zero);
  - the planted graph of 13 corpus-matched conditions (label: prerequisite effect planted at the strongest strength or in
    the gated generators = positive; no prerequisite effect = negative; matched strengths are not labelled).
Each case is audited on five subsamples (halves of the simulated worlds' training learners; the control subsamples);
an auditor deploys a graph when it passes in at least 4 of 5 runs. Usage: python r37_benchmark.py <case> <frac> <sub>"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r35_ngselect import edge_stats, residualize, load, transition_support, rewire
from r35_seqnull import fit_additive, dstat, dirstat
import r14_controls as R14, r20_controls as R20, r36_online as O
OUT = f'{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/results_r37'; os.makedirs(OUT, exist_ok=True)


def zmean(G, S, ok, Hs):
    obs = float(np.mean(S[(G > 0) & ok])); nv = np.array([np.mean(S[H & ok]) for H in Hs if (H & ok).any()])
    return float((obs - nv.mean()) / nv.std(ddof=1))


def signflip(G, T, W, B=2000):
    a, b = np.nonzero(G > 0); ok = (W[a, b] >= 5) & (W[b, a] >= 5) & ~np.isnan(T[a, b]) & ~np.isnan(T[b, a]); d = (T[a, b] - T[b, a])[ok]
    if len(d) < 3: return None
    fl = np.random.default_rng(1).choice([-1, 1], (B, len(d))); return float(d.mean() / (fl * d).mean(1).std())


case, frac, sub = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); D = 20
REAL = ('junyi', 'dbe_kt22', 'a09sb', 'a09')
if case == 'a09':
    from r35_seqnull import load_assist
    tr, K, G0 = load_assist('a09', sub); names = None
else:
    df = load(case, frac, sub); K = int(df.kc.max()) + 1; tr = df[df.split == 'train'].reset_index(drop=True); names = R14.kc_names(df, K)
    if case in REAL:
        dff = load(case, 1.0, 0); K = int(dff.kc.max()) + 1; names = R14.kc_names(dff, K)
if case in REAL:   # real negatives: degree-preserving rewirings (seed 99) of each real graph, which carry no link-specific dependence
    full = G0['transition'] if case == 'a09' else (transition_support(load(case, 1.0, 0).query("split == 'train'"), K) > 0).astype(np.float32)
    base = {'transition': full}
    if case == 'junyi': base['map'] = R14.junyi_map(names)
    if case == 'dbe_kt22':
        class A_: cond = 'expert_emb'; data = 'dbe_kt22'
        base['relations'] = R20.authored(A_, load(case, 1.0, 0), K)
    G = {f'rewired_{n}': rewire(A, seed=99)[0].astype(np.float32) for n, A in base.items()}
elif case in O.WORLDS: G = O.graphs(case, names, K, load(case, 1.0, 0).query("split == 'train'"))
elif case.startswith('junyi'): G = {'planted': R14.junyi_map(names)}
else: G = {'planted': R20.named_graph(f'{R20.DATA}/{case}_true.json', names)}
T, W = edge_stats(tr, K); C, Wc = edge_stats(tr, K, nb_acc=1, nb_vol=1, vol_edges=())
TS = np.log1p(transition_support(tr, K).astype(float)); np.fill_diagonal(TS, np.nan)
Hs = {n: [rewire(A, seed=7000 + sub + r)[0] > 0 for r in range(200)] for n, A in G.items()}
R = residualize(T); RC = residualize(C)
res = dict(case=case, frac=frac, sub=sub, learners=int(tr.user.nunique()))
for n, A in G.items():
    res[n] = dict(z_cooc=zmean(A, TS, ~np.isnan(TS), Hs[n]), z_cpg=zmean(A, RC, (Wc >= 5) & ~np.isnan(RC), Hs[n]),
                  z_strat=zmean(A, R, (W >= 5) & ~np.isnan(R), Hs[n]), z_flip=signflip(A, T, W))
u = pd.factorize(tr.user)[0]; k = tr.kc.values.astype(int); y = tr.correct.values.astype(float)
x = np.log1p(tr.groupby([tr.user, tr.kc]).cumcount().values.astype(float)); p, _ = fit_additive(u, k, x, y, u.max() + 1, K)
real = {n: dstat(A, T, W, Hs[n])[0] for n, A in G.items()}; dr = {n: dirstat(A, T, W)[0] for n, A in G.items()}
nul = {n: [] for n in G}; dn = {n: [] for n in G}; rng = np.random.default_rng(500 + sub)
for _ in range(D):
    t2 = tr.copy(); t2['correct'] = (rng.random(len(p)) < p).astype(int); T2, W2 = edge_stats(t2, K)
    for n, A in G.items(): nul[n].append(dstat(A, T2, W2, Hs[n])[0]); dn[n].append(dirstat(A, T2, W2)[0])
for n in G:
    nv = np.array(nul[n]); dd = np.array(dn[n], float)
    res[n]['z_seq'] = float((real[n] - nv.mean()) / nv.std(ddof=1)); res[n]['z_dir_seq'] = float((dr[n] - np.nanmean(dd)) / np.nanstd(dd, ddof=1))
json.dump(res, open(f'{OUT}/bench_{case}_f{int(frac * 100)}_s{sub}.json', 'w'), indent=1); print(json.dumps(res))
