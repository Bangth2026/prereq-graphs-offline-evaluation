"""Release 21: every table and figure of the GraphAudit article from results_r35/*.json.
Usage: python r35_tables.py <outdir>"""
import sys, os, json, glob, re, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r35_ngselect import OUT
OD = sys.argv[1] if len(sys.argv) > 1 else OUT; os.makedirs(OD, exist_ok=True)
J = lambda p: json.load(open(p))
def rng(a, f='%.1f'): return (f % min(a)) + ('' if len(a) == 1 else ' to ' + f % max(a))
def zs(z):  # text of a z range
    return rng(z).replace('-', '−')
lines = []
def P(*a): lines.append(' '.join(str(x) for x in a))

# ---------- Table 4: simulated worlds, power curve
P('## Table 4'); rows = collections.defaultdict(list)
for f in glob.glob(f'{OUT}/graphlevel_sim_*.json'):
    d = J(f)
    for g in ('true', 'transition'): rows[(d['corpus'], g, d['learners'])].append((d[g]['z'], d[g]['p_one_sided']))
for f in glob.glob(f'{OUT}/planted_sim_*.json'):
    d = J(f)
    for g, gg in (('planted', 'true'), ('transition', 'transition')): rows[(d['corpus'], gg, d['learners'])].append((d[g]['z'], d[g]['p_one_sided']))
T4 = {}
for (w, g, n), v in sorted(rows.items()):
    z = [a for a, b in v]; k = sum(b < .05 for a, b in v); T4[(w, g, n)] = (z, k, len(v))
    P(f'| {w} | {g} | {n} | {zs(z)} | {k}/{len(v)} |')
json.dump({'|'.join(map(str, k)): v for k, v in T4.items()}, open(f'{OD}/t4.json', 'w'), indent=0)

# ---------- Table 5: corpus-matched controls
P('## Table 5'); rows = collections.defaultdict(list)
for f in glob.glob(f'{OUT}/planted_*.json'):
    d = J(f)
    if d['corpus'].startswith('sim_'): continue
    for g in ('planted', 'transition'): rows[(d['corpus'], g)].append((d[g]['z'], d[g]['p_one_sided']))
sq = collections.defaultdict(list)
for f in glob.glob(f'{OUT}/seqnull_*.json'):
    d = J(f)
    if d['frac'] == 1.0 and d['corpus'] not in ('junyi', 'dbe_kt22', 'a09', 'a12'): continue
    for g, v in d.items():
        if isinstance(v, dict):
            gg = {'map': 'planted', 'relations': 'planted'}.get(g, g) if d['corpus'] not in ('junyi', 'dbe_kt22') else g
            sq[(d['corpus'], gg, d['frac'], d['sub'])] = v
for (w, g), v in sorted(rows.items()):
    z = [a for a, b in v]; k = sum(b < .05 for a, b in v)
    s = [x for (ww, gg, fr, sb), x in sq.items() if ww == w and gg == g]
    zq = [x['z_seq'] for x in s]; ps = sum((x['z_rewire'] or 0) > 1.645 and x['z_seq'] >= 1.645 for x in s)
    P(f'| {w} | {g} | {zs(z)} | {k}/{len(v)} | ' + (f'{zs(zq)} | {ps}/{len(s)} |' if s else '— | — |'))

# ---------- Table 6: ablation
P('## Table 6'); rows = collections.defaultdict(list)
for f in glob.glob(f'{OUT}/ablation_*.json'):
    d = J(f)
    for g, v in d.items():
        if isinstance(v, dict):
            for var, r in v.items(): rows[(d['corpus'], g, var)].append((r['z'], r['p_one_sided']))
for (w, g, var), v in sorted(rows.items()):
    z = [a for a, b in v]; P(f'| {w} | {g} | {var} | {zs(z)} | {sum(b < .05 for a, b in v)}/{len(v)} |')

# ---------- Table 7: edge level
P('## Table 7'); agg = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob(f'{OUT}/recovery_*.json'):
    d = J(f); w = d['world']
    for c in ('truth+distractors', 'transition'):
        x = d[c]
        for m in ('auc_transition', 'auc_cpg', 'auc_stratified_T', 'auc_ng_residual'): agg[(w, c)][m].append(x[m])
        agg[(w, c)]['sel'].append(x['ng_select']['selected']); agg[(w, c)]['tp'].append(x['ng_select']['tp'])
        for b in ('top_transition', 'top_cpg', 'top_T'):
            if b in x and x[b]['selected']: agg[(w, c)][b].append(x[b]['precision'])
    agg[(w, 'random_only')]['sel'].append(d['random_only']['ng_select']['selected'])
for k, v in sorted(agg.items()):
    P('|', k, '|', {m: (round(float(np.nanmean(a)), 3), round(float(np.nanstd(a)), 3)) for m, a in v.items()})

# ---------- Table 8: real graphs and verdicts
P('## Table 8')
def gl(corpus, frac, g):
    out = []
    for f in glob.glob(f'{OUT}/seqnull_{corpus}_f{frac}_s*.json'):
        d = J(f); v = d[g]
        if corpus in ('a09', 'a12') and d['sub'] < 0: continue
        out.append(v)
    return out
real = [('junyi', 'map', 'Junyi expert map'), ('junyi', 'transition', 'Junyi transition-built'), ('dbe_kt22', 'relations', 'DBE-KT22 instructor relations'),
        ('dbe_kt22', 'transition', 'DBE-KT22 transition-built'), ('a09', 'transition', 'ASSISTments 2009–10 transition-built'), ('a12', 'transition', 'ASSISTments 2012–13 transition-built')]
V = {}
for c, g, lab in real:
    full = glob.glob(f'{OUT}/seqnull_{c}_f100_s0.json') if c in ('junyi', 'dbe_kt22') else glob.glob(f'{OUT}/seqnull_{c}_f100_s-1.json')
    if not full: continue
    F = J(full[0]); v = F[g]; n = F['learners']
    halves = gl(c, 50, g) if c in ('junyi', 'dbe_kt22') else gl(c, 100, g)
    passf = lambda x: (x['z_rewire'] or 0) > 1.645 and x['z_seq'] >= 1.645
    rho = np.mean([passf(x) for x in halves]) if halves else np.nan
    ev = 'SUPPORTED' if passf(v) and rho >= 0.8 else ('WEAK' if passf(v) or (v['z_rewire'] or 0) > 1.645 else 'ABSENT')
    causal = None
    if c in ('a09', 'a12'): causal = J(f'{os.path.dirname(OUT)}/results_r34/robust_{c}.json')['edge_term']
    if ev == 'SUPPORTED' and (causal is None or causal[1] > 0): verdict = 'DEPLOY' + (' (observational)' if causal is None else '')
    elif ev in ('SUPPORTED', 'WEAK'): verdict = 'TEST-ONLINE'
    else: verdict = 'DO-NOT-DEPLOY' if n >= 512 else 'COLLECT-DATA'
    V[lab] = dict(n=n, z_rewire=v['z_rewire'], z_null=v['z_rewire_null_mean'], z_seq=v['z_seq'], rho=rho, nh=len(halves), evidence=ev, causal=causal, verdict=verdict)
    P(f"| {lab} | {n} | {v['z_rewire']:.1f} | {v['z_rewire_null_mean']:.1f} | {v['z_seq']:.1f} | {rho:.1f} ({len(halves)}) | {ev} | {causal} | {verdict} |")
json.dump(V, open(f'{OD}/verdicts.json', 'w'), indent=1)
open(f'{OD}/tables_raw.md', 'w').write('\n'.join(lines)); print('\n'.join(lines))
