"""Release 21: edge recovery in simulated worlds whose true graph is known (NG-Select against baselines of equal size).
Candidates: (i) the true graph plus as many random directed distractor edges; (ii) the transition-built graph of the logs.
Usage: python r35_recovery.py <world> <sub>"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r35_ngselect import edge_stats, ng_select, topk, prf, load, transition_support, residualize, OUT
w, sub = sys.argv[1], int(sys.argv[2]); t0 = time.time()
df = load(w, 0.5, sub); K = int(df.kc.max()) + 1; tr = df[df.split == 'train']
Z = np.load(f'{os.path.dirname(OUT)}/data/{w if not w.startswith("sim_pfa") else "sim_dbe_mix"}_world.npz')
truth = (Z['A'] > 0).astype(np.float32)[:K, :K]
T, Wt = edge_stats(tr, K); rng = np.random.default_rng(100 + sub)
C, _ = edge_stats(tr, K, nb_acc=1, nb_vol=1, vol_edges=())  # unstratified conditional-probability gap (CPG baseline)
from sklearn.metrics import roc_auc_score
cand = {}
D = np.zeros_like(truth); free = np.argwhere((truth == 0) & ~np.eye(K, dtype=bool) & (truth.T == 0))
for i in rng.choice(len(free), int(truth.sum()), replace=False): D[tuple(free[i])] = 1
cand['truth+distractors'] = np.maximum(truth, D)
cand['transition'] = (transition_support(tr, K) > 0).astype(np.float32)
cand['random_only'] = D.copy()  # no true edge: every selection is a false discovery
res = dict(world=w, sub=sub, K=K, true_edges=int(truth.sum()))
for cn, G in cand.items():
    S, p = ng_select(G, T, Wt, seed=1000 * sub)
    k = int(S.sum()); mu = transition_support(tr, K)
    r = dict(candidates=int(G.sum()), true_in_candidates=int((G * truth).sum()), ng_select=prf(S, truth))
    if k:
        r['top_T'] = prf(topk(T, G, k), truth); r['top_residual'] = prf(topk(residualize(T), G, k), truth); r['top_transition'] = prf(topk(mu, G, k), truth)
        rr = [prf(topk(rng.random(G.shape), G, k), truth)['precision'] for _ in range(200)]
        r['random_precision_mean'] = float(np.nanmean(rr))
    m = (G > 0) & ~np.isnan(T); yy = truth[m]
    if 0 < yy.sum() < len(yy):
        for lab, sc in (('transition', mu), ('cpg', C), ('stratified_T', T), ('ng_residual', residualize(T))):
            r[f'auc_{lab}'] = float(roc_auc_score(yy, np.nan_to_num(sc[m], nan=-9)))
    if k: r['top_cpg'] = prf(topk(C, G, k), truth)
    r['all_candidates'] = prf(G, truth); res[cn] = r
res['seconds'] = round(time.time() - t0, 1)
json.dump(res, open(f'{OUT}/recovery_{w}_s{sub}.json', 'w'), indent=1); print(json.dumps(res))
