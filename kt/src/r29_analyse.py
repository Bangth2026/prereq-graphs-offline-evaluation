"""Release 15.0.0: the calibrated learning-mediated generator on real DBE-KT22 sequences (reviewer report on V3, N4).
Three forms (r29_bktcal.py): free (prerequisites play no role), learnonly (prerequisites only slow learning; initial mastery
independent of the graph) and gated (slowed learning and graph-consistent initial mastery), each calibrated to the corpus's
overall and first-attempt proportions correct and spread of learners. Five subsamples at 50%.
Edge term of the true graph pooled and within KC, total gains, and paired differences learnonly - free, gated - free.
Output: results_r29/controls_r29.json"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r27_analyse import edge, summ, paired
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r29'; D = f'{REPO}/runs_r29/bkc'
res = {}; P = {}
for form in ('free', 'learnonly', 'gated'):
    w = f'dbe_kt22_bkc_{form}'
    P[form] = edge(D, w, 50, 'true_emb', 'true_dp_emb', range(10)); res[form] = summ(P[form])
    res[form]['total'] = summ(edge(D, w, 50, 'true_emb', 'empty', range(10))); res[form]['dp_total'] = summ(edge(D, w, 50, 'true_dp_emb', 'empty', range(10)))
    ctrl = [json.load(open(f'{D}/{w}__f50__s{s}__empty__steps.json'))['test_auc_first'] for s in range(10) if os.path.exists(f'{D}/{w}__f50__s{s}__empty__steps.json')]
    res[form]['control_auc_first'] = float(np.mean(ctrl)) if ctrl else None
res['paired'] = {f'{a} - free': paired(P[a], P['free']) for a in ('learnonly', 'gated')}
res['paired']['gated - learnonly'] = paired(P['gated'], P['learnonly'])
res['bktcal'] = json.load(open(f'{OUT}/bktcal.json'))
json.dump(res, open(f'{OUT}/controls_r29.json', 'w'), indent=1)
f = lambda t: (None if t.get('mean') is None else round(t['mean'], 4), round(t.get('lo') or np.nan, 4), round(t.get('hi') or np.nan, 4), t.get('n'))
for k in ('free', 'learnonly', 'gated'):
    v = res[k]; print(k, 'edge', f(v['pooled']), 'within', f(v['within_kc']), 'total', f(v['total']['pooled']), 'dp_total', f(v['dp_total']['pooled']), 'ctrl', v['control_auc_first'])
for k, v in res['paired'].items(): print(k, f(v['pooled']), f(v['within_kc']))
