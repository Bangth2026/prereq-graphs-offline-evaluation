"""Release 23: decision benchmark table (r37_benchmark.py outputs) and threshold sensitivity of GraphAudit."""
import os, sys, json, glob, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); B = f'{ROOT}/results_r37'
POS = {'junyi_c2t_a2p13', 'junyi_cmpc_a6', 'dbe_kt22_c2t_a7p44', 'dbe_kt22_c2l_a12', 'dbe_kt22_bkc_gated', 'dbe_kt22_bkt_gated'}
NEG = {'junyi_c2t_a0', 'junyi_cmpc_a0', 'dbe_kt22_c2t_a0', 'dbe_kt22_bkc_free', 'dbe_kt22_bkc_freerev', 'dbe_kt22_bkc_freernd', 'dbe_kt22_bkt_free'}
LABEL = os.environ.get('LABEL', 'consequence')   # consequence: gating beats no gate; link: gating beats the rewired graph
cases = {}
for w in ('sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_pfa_mix0'):
    J = json.load(open(f'{ROOT}/results_r36/loop_{w}.json'))
    if LABEL == 'link':   # helps against no gate AND against a gate with the same degrees but random links
        for g, e in J['effect_vs_none'].items():
            cases[(w, g)] = int(e['ci'][0] > 0 and g != 'rewired' and J['effect_vs_rewired'][g]['ci'][0] > 0)
    else:
        for g, e in J['effect_vs_none'].items(): cases[(w, g)] = int(e['ci'][0] > 0)
for c in POS: cases[(c, 'planted')] = 1
for c in NEG: cases[(c, 'planted')] = 0
for c, gs in (('junyi', ('map', 'transition')), ('dbe_kt22', ('relations', 'transition')), ('a09sb', ('transition',)), ('a09', ('transition',))):
    for g in gs: cases[(c, 'rewired_' + g)] = 0
runs = {}
for f in glob.glob(f'{B}/bench_*.json'):
    d = json.load(open(f))
    for g, v in d.items():
        if isinstance(v, dict) and (d['case'], g) in cases: runs.setdefault((d['case'], g), []).append(v)
def rules(z):
    ok = lambda v, k: v.get(k) is not None and v[k] >= z
    return {'Co-occurrence': lambda v: ok(v, 'z_cooc'), 'Unstratified gap': lambda v: ok(v, 'z_cpg'), 'Stratified, rewired null': lambda v: ok(v, 'z_strat'),
            '+ sequence null': lambda v: ok(v, 'z_strat') and ok(v, 'z_seq'), '+ sign-flip orientation': lambda v: ok(v, 'z_strat') and ok(v, 'z_flip'),
            'GraphAudit (all tiers)': lambda v: ok(v, 'z_strat') and ok(v, 'z_seq') and ok(v, 'z_dir_seq')}
def metrics(rule, kmin):
    tp = fp = fn = tn = 0; harm_dep = 0; harm = 0
    for key, lab in cases.items():
        r = runs.get(key, [])
        if len(r) < 5: continue
        dep = sum(rule(v) for v in r) >= kmin
        tp += dep and lab; fp += dep and not lab; fn += (not dep) and lab; tn += (not dep) and not lab
    pr = tp / (tp + fp) if tp + fp else float('nan'); rc = tp / (tp + fn); sp = tn / (tn + fp)
    mcc = ((tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))) if (tp + fp) and (tn + fn) else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=pr, recall=rc, specificity=sp, bal_acc=(rc + sp) / 2, mcc=float(mcc))
out = {'n_cases': sum(len(runs.get(k, [])) >= 5 for k in cases), 'positives': sum(l for k, l in cases.items() if len(runs.get(k, [])) >= 5)}
out['main'] = {n: metrics(r, 4) for n, r in rules(1.645).items()}
out['sensitivity'] = {f'z={z},k={k}': metrics(rules(z)['GraphAudit (all tiers)'], k) for z in (1.282, 1.645, 2.326) for k in (3, 4, 5)}
json.dump(out, open(f'{B}/benchmark_{LABEL}.json', 'w'), indent=1)
print(out['n_cases'], out['positives'])
for n, m in out['main'].items(): print(f"{n:28s} TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']} prec {m['precision']:.2f} rec {m['recall']:.2f} spec {m['specificity']:.2f} bal {m['bal_acc']:.2f} mcc {m['mcc']:.2f}")
for n, m in out['sensitivity'].items(): print(f"{n:14s} TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']} prec {m['precision']:.2f} rec {m['recall']:.2f} spec {m['specificity']:.2f} mcc {m['mcc']:.2f}")
