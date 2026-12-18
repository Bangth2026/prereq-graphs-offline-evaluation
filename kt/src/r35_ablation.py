"""Release 21: ablation of the graph-level audit. For every audited graph the null-graph test is repeated with each of
its two design choices removed: stratification (unstratified conditional-probability gap, CPG) and residualization
(raw statistic). A co-occurrence auditor (transition support of the graph's edges against its rewirings) is added as the
naive baseline. Usage: python r35_ablation.py <corpus> <frac> <sub>"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r35_ngselect import edge_stats, residualize, load, transition_support, rewire, OUT
import r14_controls as R14


def level(G, S, ok, Hs):
    obs = float(np.mean(S[(G > 0) & ok])); nv = []
    for H in Hs:
        m = H & ok
        if m.any(): nv.append(float(np.mean(S[m])))
    nv = np.asarray(nv); sd = float(nv.std(ddof=1))
    return dict(z=float((obs - nv.mean()) / sd) if sd > 0 else None, p_one_sided=float((1 + (nv >= obs).sum()) / (1 + len(nv))))


name, frac, sub = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
df = load(name, frac, sub); K = int(df.kc.max()) + 1; tr = df[df.split == 'train']; names = R14.kc_names(df, K)
T, W = edge_stats(tr, K); C, Wc = edge_stats(tr, K, nb_acc=1, nb_vol=1, vol_edges=())
TS = transition_support(tr, K).astype(float); np.fill_diagonal(TS, np.nan)
graphs = {'transition': (transition_support(tr, K) > 0).astype(np.float32)}
if name.startswith('sim_'): graphs['true'] = (np.load(f'{os.path.dirname(OUT)}/data/sim_dbe_mix_world.npz')['A'] > 0).astype(np.float32)[:K, :K]
elif name == 'junyi': graphs['authored_map'] = R14.junyi_map(names)
elif name == 'dbe_kt22':
    import r20_controls as R20
    class A_: cond = 'expert_emb'; data = name
    graphs['authored_relations'] = R20.authored(A_, df, K)
variants = {'full': residualize(T), 'no_residual': T, 'no_strata': residualize(C), 'no_strata_no_residual': C,
            'cooccurrence': np.log1p(TS)}
okv = {'full': W >= 5, 'no_residual': W >= 5, 'no_strata': Wc >= 5, 'no_strata_no_residual': Wc >= 5,
       'cooccurrence': np.ones_like(W, dtype=bool)}
res = dict(corpus=name, frac=frac, sub=sub)
for g, G in graphs.items():
    Hs = [rewire(G, seed=7000 + sub + r)[0] > 0 for r in range(500)]
    res[g] = {v: level(G, S, okv[v] & ~np.isnan(S), Hs) for v, S in variants.items()}
json.dump(res, open(f'{OUT}/ablation_{name}_f{int(frac*100)}_s{sub}.json', 'w'), indent=1); print(json.dumps(res))
