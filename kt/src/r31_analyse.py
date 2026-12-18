"""Release 17.0.0 (reviewer report on V6).
M4  sim_dbe_mix: the edge term of G* given to the tracer in its prerequisite direction (archived runs), reversed and
    randomly oriented (generator unchanged; runs_r31/orient), 10%, five subsamples; paired changes. Reproduction check of
    one archived run (runs_r31/repro).
M3  Junyi calibrated answer-level control (threshold form): ten subsamples per strength (0-3 from runs_r27/cmpc2, 4-9 from
    runs_r31/cmpc): edge term, within KC, total gain, paired changes from alpha = 0.
Output: results_r31/controls_r31.json"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r27_analyse import edge, summ, paired
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r31'; os.makedirs(OUT, exist_ok=True)
res = {}
P = {}
P['true direction'] = {**edge(f'{REPO}/runs_r22_sim', 'sim_dbe_mix', 10, 'true_emb', 'true_dp_emb', range(3)), **edge(f'{REPO}/runs_r23_sim', 'sim_dbe_mix', 10, 'true_emb', 'true_dp_emb', range(3, 5))}
for v in ('rev', 'rnd'): P[v] = edge(f'{REPO}/runs_r31/orient', f'sim_dbe_mix{v}', 10, 'true_emb', 'true_dp_emb', range(5))
res['sim_dbe_mix_orientation'] = {k: summ(v) for k, v in P.items()}
res['sim_dbe_mix_orientation_paired'] = {f'{v} - true direction': paired(P[v], P['true direction']) for v in ('rev', 'rnd')}
a = json.load(open(f'{REPO}/runs_r22_sim/sim_dbe_mix__f10__s0__true_emb__steps.json')); b = json.load(open(f'{REPO}/runs_r31/repro/sim_dbe_mix__f10__s0__true_emb__steps.json'))
res['reproduction'] = dict(archived=a['test_auc_first'], rerun=b['test_auc_first'], identical=a['test_auc_first'] == b['test_auc_first'])
J = {}
for w in ('junyi_c2t_a0', 'junyi_c2t_a0p64', 'junyi_c2t_a2p13'):
    e = {**edge(f'{REPO}/runs_r27/cmpc2', w, 10, 'map_emb', 'map_dp_emb', range(4)), **edge(f'{REPO}/runs_r31/cmpc', w, 10, 'map_emb', 'map_dp_emb', range(4, 10))}
    t = {**edge(f'{REPO}/runs_r27/cmpc2', w, 10, 'map_emb', 'empty', range(4)), **edge(f'{REPO}/runs_r31/cmpc', w, 10, 'map_emb', 'empty', range(4, 10))}
    J[w] = e; res[w] = dict(edge=summ(e), total=summ(t), edge_first4=summ({k: v for k, v in e.items() if k < 4}), edge_new6=summ({k: v for k, v in e.items() if k >= 4}))
res['junyi_paired'] = {f'{w} - a0': paired(J[w], J['junyi_c2t_a0']) for w in ('junyi_c2t_a0p64', 'junyi_c2t_a2p13')}
json.dump(res, open(f'{OUT}/controls_r31.json', 'w'), indent=1)
f = lambda t: (None if t.get('mean') is None else round(t['mean'], 4), round(t.get('lo') or np.nan, 4), round(t.get('hi') or np.nan, 4), t.get('n'))
for k, v in res['sim_dbe_mix_orientation'].items(): print('sim', k, f(v['pooled']), f(v['within_kc']))
for k, v in res['sim_dbe_mix_orientation_paired'].items(): print('sim', k, f(v['pooled']), f(v['within_kc']))
print(res['reproduction'])
for w in J: print(w, 'edge', f(res[w]['edge']['pooled']), 'within', f(res[w]['edge']['within_kc']), 'total', f(res[w]['total']['pooled']), 'first4', f(res[w]['edge_first4']['pooled']), 'new6', f(res[w]['edge_new6']['pooled']))
for k, v in res['junyi_paired'].items(): print(k, f(v['pooled']), f(v['within_kc']))
