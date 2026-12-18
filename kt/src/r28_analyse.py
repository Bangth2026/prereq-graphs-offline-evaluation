"""Release 14.0.0: positive controls added for the reviewer report on V2 (M5).
1. alpha_match of the calibrated controls on Junyi (junyi_c2t_a0p64) and DBE-KT22 (dbe_kt22_c2t_a0p3): edge term and its
   paired change from alpha = 0.
2. The learning-mediated generator on real DBE-KT22 sequences (dbe_kt22_bkt_free / _gated, r28_bktgen.py): edge term of the
   true graph pooled and within KC, total gains over the empty graph, paired change gated - free.
3. Headroom: total gain of the true graph and of its rewiring over the empty graph in every DBE-KT22 control, and the
   control's own first-attempt AUC.
Output: results_r28/controls_r28.json"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r27_analyse import edge, summ, paired, tint
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r28'
R27 = f'{REPO}/runs_r27/cmpc2'; BKT = f'{REPO}/runs_r28/bkt'
res = {}
P = {}
for w, d, fr, a, b in (('junyi_c2t_a0', R27, 10, 'map_emb', 'map_dp_emb'), ('junyi_c2t_a0p64', R27, 10, 'map_emb', 'map_dp_emb'), ('junyi_c2t_a2p13', R27, 10, 'map_emb', 'map_dp_emb'),
                       ('dbe_kt22_c2t_a0', R27, 50, 'true_emb', 'true_dp_emb'), ('dbe_kt22_c2t_a0p3', R27, 50, 'true_emb', 'true_dp_emb'), ('dbe_kt22_c2t_a7p44', R27, 50, 'true_emb', 'true_dp_emb'),
                       ('dbe_kt22_bkt_free', BKT, 50, 'true_emb', 'true_dp_emb'), ('dbe_kt22_bkt_gated', BKT, 50, 'true_emb', 'true_dp_emb')):
    P[w] = edge(d, w, fr, a, b, range(10)); res[w] = summ(P[w])
    res[w]['total'] = summ(edge(d, w, fr, a, 'empty', range(10))); res[w]['dp_total'] = summ(edge(d, w, fr, b, 'empty', range(10)))
    ctrl = []
    for s in range(10):
        p = f'{d}/{w}__f{fr}__s{s}__empty__steps.json'
        if os.path.exists(p): ctrl.append(json.load(open(p))['test_auc_first'])
    res[w]['control_auc_first'] = float(np.mean(ctrl)) if ctrl else None
res['paired'] = {k: paired(P[a], P[b]) for k, (a, b) in {'Junyi calibrated, match - 0': ('junyi_c2t_a0p64', 'junyi_c2t_a0'), 'Junyi calibrated, strong - 0': ('junyi_c2t_a2p13', 'junyi_c2t_a0'),
                                                         'DBE calibrated, match - 0': ('dbe_kt22_c2t_a0p3', 'dbe_kt22_c2t_a0'), 'DBE calibrated, strong - 0': ('dbe_kt22_c2t_a7p44', 'dbe_kt22_c2t_a0'),
                                                         'DBE learning-mediated, gated - free': ('dbe_kt22_bkt_gated', 'dbe_kt22_bkt_free')}.items()}
res['bktgen'] = json.load(open(f'{OUT}/bktgen.json'))
json.dump(res, open(f'{OUT}/controls_r28.json', 'w'), indent=1)
f = lambda t: (None if t.get('mean') is None else round(t['mean'], 4), round(t.get('lo') or np.nan, 4), round(t.get('hi') or np.nan, 4), t.get('n'))
for k, v in res.items():
    if k in ('paired', 'bktgen'): continue
    print(k, 'edge', f(v['pooled']), 'within', f(v['within_kc']), 'total', f(v['total']['pooled']), 'dp_total', f(v['dp_total']['pooled']), 'ctrl', v['control_auc_first'])
for k, v in res['paired'].items(): print(k, f(v['pooled']), f(v['within_kc']))
