"""Release 21: NG-Select on real corpora, scored against the authored graph (Junyi map; DBE-KT22 instructor relations,
undirected) as a proxy truth. Reports, among the candidate edges of the transition-built graph, how well each score
ranks the authored edges (AUC), and the precision of NG-Select and of equal-size baselines.
Usage: python r35_real.py junyi|dbe_kt22 <frac> <sub>"""
import sys, os, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r35_ngselect import edge_stats, ng_select, topk, prf, load, transition_support, residualize, OUT
import r14_controls as R14
from sklearn.metrics import roc_auc_score
name, frac, sub = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); t0 = time.time()
df = load(name, frac, sub); K = int(df.kc.max()) + 1; tr = df[df.split == 'train']; names = R14.kc_names(df, K)
if name == 'junyi': A = R14.junyi_map(names)
else:
    import r20_controls as R20
    A = R20.named_graph(f'{os.path.dirname(OUT)}/data/{name}_expert.json', names)
und = np.maximum(A, A.T) > 0
T, W = edge_stats(tr, K); Rz = residualize(T); mu = transition_support(tr, K)
res = dict(corpus=name, frac=frac, sub=sub, K=K, learners=int(tr.user.nunique()), authored_edges=int((A > 0).sum()))
off = ~np.eye(K, dtype=bool) & ~np.isnan(Rz) & (W >= 5)
for lab, sc in (('T', T), ('residual', Rz), ('transition', mu)):
    y = und[off]; res[f'auc_all_pairs_{lab}'] = float(roc_auc_score(y, np.nan_to_num(sc[off], nan=-9))) if y.any() else None
for cn, G in (('transition', (mu > 0).astype(np.float32)), ('authored_oriented', None)):
    if G is None: continue
    m = (G > 0) & off; y = und[m]
    r = dict(candidates=int(G.sum()), authored_in_candidates=int((G * und).sum()))
    for lab, sc in (('T', T), ('residual', Rz), ('transition', mu)):
        r[f'auc_{lab}'] = float(roc_auc_score(y, sc[m])) if 0 < y.sum() < len(y) else None
    S, p = ng_select(G, T, W, seed=1000 * sub); k = int(S.sum()); r['ng_select'] = prf(S, und.astype(np.float32))
    if k:
        r['top_transition'] = prf(topk(mu, G, k), und.astype(np.float32)); r['top_T'] = prf(topk(T, G, k), und.astype(np.float32))
        rng = np.random.default_rng(1); r['random_precision_mean'] = float(np.nanmean([prf(topk(rng.random(G.shape), G, k), und.astype(np.float32))['precision'] for _ in range(200)]))
    res[cn] = r
    np.save(f'{OUT}/ngsel_{name}_f{int(frac*100)}_s{sub}_{cn}.npy', S)
res['seconds'] = round(time.time() - t0, 1)
json.dump(res, open(f'{OUT}/real_{name}_f{int(frac*100)}_s{sub}.json', 'w'), indent=1); print(json.dumps(res))
