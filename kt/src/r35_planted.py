"""Release 21: planted-effect calibration of the graph-level audit. Every corpus-matched control (real KC sequences of
Junyi or DBE-KT22 with answers drawn from a model in which a known graph matters with strength alpha, alpha = 0 being the
negative control) and the two extra simulated worlds (reversed and random true graph) are audited with their planted
graph and with the transition-built graph. Usage: python r35_planted.py <world> <frac> <sub>"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r35_ngselect import edge_stats, graph_level, load, transition_support, OUT
import r14_controls as R14, r20_controls as R20
name, frac, sub = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
df = load(name, frac, sub); K = int(df.kc.max()) + 1; tr = df[df.split == 'train']; names = R14.kc_names(df, K)
T, W = edge_stats(tr, K)
graphs = {'transition': (transition_support(tr, K) > 0).astype(np.float32)}
graphs['planted'] = R14.junyi_map(names) if name.startswith('junyi') else R20.named_graph(f'{R20.DATA}/{name}_true.json', names)
res = dict(corpus=name, frac=frac, sub=sub, learners=int(tr.user.nunique()))
for g, G in graphs.items(): res[g] = graph_level(G, T, W, seed=7000 + sub)
json.dump(res, open(f'{OUT}/planted_{name}_f{int(frac*100)}_s{sub}.json', 'w'), indent=1); print(json.dumps(res))
