"""Release 21b: tables of the GraphAudit article built from seqnull_*.json (dependence: rewired and sequence nulls;
orientation: Algorithm 5) with five subsamples per condition. Usage: python r35_tables2.py"""
import os, sys, json, glob, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r35_ngselect import OUT
J = lambda p: json.load(open(p)); Z = 1.645
def R(a): a = [x for x in a if x is not None and not np.isnan(x)]; return ('—' if not a else (f'{min(a):.1f}' if len(a) == 1 else f'{min(a):.1f} to {max(a):.1f}')).replace('-', '−')
def runs(c, fr):
    out = []
    for f in sorted(glob.glob(f'{OUT}/seqnull_{c}_f{fr}_s*.json')):
        d = J(f)
        if d['sub'] >= 0: out.append(d)
    return out
def row(ds, g):
    v = [d[g] for d in ds]; n = len(v)
    dep = [(x['z_rewire'] or 0) >= Z and x['z_seq'] >= Z for x in v]; ori = [(x['z_dir_seq'] or -9) >= Z for x in v]
    return dict(n=n, zr=R([x['z_rewire'] for x in v]), zq=R([x['z_seq'] for x in v]), zd=R([x['z_dir_seq'] for x in v]),
                zf=R([x['z_dir_flip'] for x in v]), dep=sum(dep), ori=sum(ori), both=sum(a and b for a, b in zip(dep, ori)))
out = {}
for c, fr in [(x, 50) for x in ('sim_dbe', 'sim_dbe_mix', 'sim_dbe_mixrev', 'sim_dbe_mixrnd', 'sim_pfa_mix', 'sim_pfa_mix0',
              'dbe_kt22_c2t_a0', 'dbe_kt22_c2t_a0p3', 'dbe_kt22_c2t_a7p44', 'dbe_kt22_c2l_a0p87', 'dbe_kt22_c2l_a12',
              'dbe_kt22_bkc_free', 'dbe_kt22_bkc_learnonly', 'dbe_kt22_bkc_gated', 'dbe_kt22_bkc_freerev', 'dbe_kt22_bkc_freernd',
              'dbe_kt22_bkt_free', 'dbe_kt22_bkt_gated')] + [(x, 25) for x in ('junyi_c2t_a0', 'junyi_c2t_a0p64', 'junyi_c2t_a2p13',
              'junyi_cmpc_a0', 'junyi_cmpc_a2p27', 'junyi_cmpc_a6')]:
    ds = runs(c, fr)
    if not ds: continue
    for g in [k for k, v in ds[0].items() if isinstance(v, dict)]:
        r = row(ds, g); out[f'{c}|{g}'] = r
        print(f"| {c} | {g} | {r['zr']} | {r['zq']} | {r['dep']}/{r['n']} | {r['zd']} | {r['zf']} | {r['ori']}/{r['n']} | {r['both']}/{r['n']} |")
print('## real')
V = {}
for c, g, lab in [('junyi', 'map', 'Junyi expert map'), ('junyi', 'transition', 'Junyi transition-built'), ('dbe_kt22', 'relations', 'DBE-KT22 instructor relations (oriented)'),
                  ('dbe_kt22', 'transition', 'DBE-KT22 transition-built'), ('a09', 'transition', 'ASSISTments 2009–10 transition-built'), ('a12', 'transition', 'ASSISTments 2012–13 transition-built')]:
    full = glob.glob(f'{OUT}/seqnull_{c}_f100_s' + ('0' if c in ('junyi', 'dbe_kt22') else '-1') + '.json')
    if not full: continue
    F = J(full[0]); v = F[g]; halves = [d[g] for d in runs(c, 50 if c in ('junyi', 'dbe_kt22') else 100)]
    pas = lambda x: (x['z_rewire'] or 0) >= Z and x['z_seq'] >= Z; ori = lambda x: (x['z_dir_seq'] or -9) >= Z
    rho = float(np.mean([pas(x) for x in halves])); rho_o = float(np.mean([ori(x) for x in halves]))
    dep = 'SUPPORTED' if pas(v) and rho >= .8 else ('WEAK' if pas(v) or (v['z_rewire'] or 0) >= Z else 'ABSENT')
    oriented = ori(v) and rho_o >= .8
    causal = J(f'{os.path.dirname(OUT)}/results_r34/robust_{c}.json')['edge_term'] if c in ('a09', 'a12') else None
    if dep == 'SUPPORTED' and oriented and (causal is None or causal[1] > 0): ver = 'DEPLOY' + (' (observational)' if causal is None else '')
    elif dep in ('SUPPORTED', 'WEAK'): ver = 'TEST-ONLINE (' + ('sequences' if not pas(v) else 'replication' if dep == 'WEAK' else 'undirected' if not oriented else 'causal null') + ')'
    else: ver = 'DO-NOT-DEPLOY'
    V[lab] = dict(n=F['learners'], z_rewire=v['z_rewire'], z_null=v['z_rewire_null_mean'], z_seq=v['z_seq'], rho=rho, z_dir=v['z_dir_seq'], z_flip=v['z_dir_flip'],
                  dir_pairs=v['dir_pairs'], rho_dir=rho_o, dependence=dep, oriented=oriented, causal=causal, verdict=ver)
    print(f"| {lab} | {F['learners']} | {v['z_rewire']:.1f} | {v['z_rewire_null_mean']:.1f} | {v['z_seq']:.1f} | {rho:.1f} | {dep} | {v['z_dir_seq']:.1f} ({v['dir_pairs']}) | {rho_o:.1f} | {causal} | {ver} |")
json.dump(dict(controls=out, real=V), open(f'{OUT}/tables2.json', 'w'), indent=1)
