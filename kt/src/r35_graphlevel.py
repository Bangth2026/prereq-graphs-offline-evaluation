"""Release 21: graph-level NG test for every graph the study audits (simulated truths, authored maps, transition-built
graphs), per training subsample. Usage: python r35_graphlevel.py <corpus> <frac> <sub>"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r35_ngselect import edge_stats, graph_level, load, transition_support, OUT
import r14_controls as R14
name, frac, sub = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
df = load(name, frac, sub); K = int(df.kc.max()) + 1; tr = df[df.split == 'train']; names = R14.kc_names(df, K)
T, W = edge_stats(tr, K); graphs = {'transition': (transition_support(tr, K) > 0).astype(np.float32)}
if name.startswith('sim_'): graphs['true'] = (np.load(f'{os.path.dirname(OUT)}/data/sim_dbe_mix_world.npz')['A'] > 0).astype(np.float32)[:K, :K]
elif name == 'junyi': graphs['authored_map'] = R14.junyi_map(names)
elif name == 'dbe_kt22':
    import r20_controls as R20
    class A_: cond = 'expert_emb'; data = name
    graphs['authored_relations'] = R20.authored(A_, df, K)
res = dict(corpus=name, frac=frac, sub=sub, learners=int(tr.user.nunique()))
for g, G in graphs.items(): res[g] = graph_level(G, T, W, seed=7000 + sub)
json.dump(res, open(f'{OUT}/graphlevel_{name}_f{int(frac*100)}_s{sub}.json', 'w'), indent=1); print(json.dumps(res))
