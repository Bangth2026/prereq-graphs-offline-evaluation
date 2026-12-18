"""Release 19.0.0 (reviewer report on V8, M4.1, M4.2, M5): analyses of the new prediction runs.
  sim0      edge term of G* in sim_pfa_mix0 (no prerequisite effect on learning) and in sim_pfa_mix (runs_r25_sim), 10%, five
            subsamples, and the paired CHANGE when the effect is switched on: the simulated counterpart of the paired changes of
            the corpus-matched controls.
  dbe_sym   real DBE-KT22, 50%, five subsamples: total gain and edge term of the instructor relations oriented by first
            encounter (expert_emb, expert_dp_emb) and undirected (sym_emb, symrw_emb); paired difference of the edge terms.
  bkc_sym   calibrated free-form learning-level control (no prerequisite role): edge term of the undirected true graph, beside
            the first-encounter, reversed and random orientations of release 16 (results_r30/orientation.json).
  repro     archived Junyi control runs of both batches rerun with the current code.
Output: results_r33/controls_r33.json"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r27_analyse import edge, summ, paired
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r33'
from scipy.stats import t as tdist
res = {}
e0 = edge(f'{REPO}/runs_r33/sim0', 'sim_pfa_mix0', 10, 'true_emb', 'true_dp_emb', range(5)); e1 = edge(f'{REPO}/runs_r25_sim', 'sim_pfa_mix', 10, 'true_emb', 'true_dp_emb', range(5))
t0 = edge(f'{REPO}/runs_r33/sim0', 'sim_pfa_mix0', 10, 'true_emb', 'empty', range(5)); t1 = edge(f'{REPO}/runs_r25_sim', 'sim_pfa_mix', 10, 'true_emb', 'empty', range(5))
res['sim0'] = dict(edge_off=summ(e0), edge_on=summ(e1), total_off=summ(t0), total_on=summ(t1), change_on_minus_off=paired(e1, e0))
D = f'{REPO}/runs_r33/dbe_pred'
E = {k: edge(D, 'dbe_kt22', 50, a, b, range(5)) for k, (a, b) in {'oriented: total': ('expert_emb', 'empty'), 'oriented: edge': ('expert_emb', 'expert_dp_emb'),
     'undirected: total': ('sym_emb', 'empty'), 'undirected: edge': ('sym_emb', 'symrw_emb'), 'oriented rewired - empty': ('expert_dp_emb', 'empty'),
     'undirected rewired - empty': ('symrw_emb', 'empty'), 'undirected - oriented': ('sym_emb', 'expert_emb')}.items()}
res['dbe_sym'] = {k: summ(v) for k, v in E.items()}
res['dbe_sym']['edge: undirected - oriented (paired)'] = paired(E['undirected: edge'], E['oriented: edge'])
B = edge(f'{REPO}/runs_r33/bkc', 'dbe_kt22_bkc_free', 50, 'sym_emb', 'symrw_emb', range(5))
fe = edge(f'{REPO}/runs_r29/bkc', 'dbe_kt22_bkc_free', 50, 'true_emb', 'true_dp_emb', range(5))
if not fe: fe = {**edge(f'{REPO}/runs_r29/bkc', 'dbe_kt22_bkc_free', 50, 'true_emb', 'true_dp_emb', range(5))}
res['bkc_sym'] = dict(undirected=summ(B), first_encounter=summ(fe), paired_undirected_minus_first=paired(B, fe),
                      release16=json.load(open(f'{REPO}/results_r30/orientation.json')))
rp = {}
for s, d in ((0, 'runs_r27/cmpc2'), (5, 'runs_r31/cmpc')):
    a = f'{REPO}/{d}/junyi_c2t_a0__f10__s{s}__map_emb__steps.json'; b = f'{REPO}/runs_r33/repro/junyi_c2t_a0__f10__s{s}__map_emb__steps.json'
    if os.path.exists(b): x, y = json.load(open(a))['test_auc_first'], json.load(open(b))['test_auc_first']; rp[s] = dict(archived=x, rerun=y, identical=x == y)
res['repro'] = rp
json.dump(res, open(f'{OUT}/controls_r33.json', 'w'), indent=1)
f = lambda t: (None if t.get('mean') is None else round(t['mean'], 4), round(t.get('lo') or np.nan, 4), round(t.get('hi') or np.nan, 4), t.get('n'))
for k in ('edge_off', 'edge_on', 'total_off', 'total_on'): print('sim0', k, f(res['sim0'][k]['pooled']), f(res['sim0'][k]['within_kc']))
print('sim0 change', f(res['sim0']['change_on_minus_off']['pooled']), f(res['sim0']['change_on_minus_off']['within_kc']))
for k, v in res['dbe_sym'].items(): print('dbe', k, f(v['pooled']), f(v['within_kc']))
print('bkc undirected', f(res['bkc_sym']['undirected']['pooled']), 'first-enc', f(res['bkc_sym']['first_encounter']['pooled']), 'paired', f(res['bkc_sym']['paired_undirected_minus_first']['pooled']))
print('repro', rp)
