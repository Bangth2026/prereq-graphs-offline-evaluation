"""Release 19.0.0 (reviewer report on UMUAI 30.11 V8): re-analyses of existing results, no new training.
  hundred    M6.3  gain of the support graph at 100%: intervals that include seed variation (t over the three seed means;
                   crossed bootstrap over corpora and seeds), beside the t interval over corpus means of earlier versions.
  batch      M4.2  Junyi calibrated answer-level control: subsamples 0-3 (runs of release 13.0.0) against 4-9 (release 17.0.0):
                   edge term by strength and batch, change from alpha = 0 by batch, batch x strength interaction (Welch),
                   conclusions from the later batch alone.
  mde        M4.3  minimum detectable paired change (80% power, two-sided 5%, paired t): MDE = hw (1 + t_.80 / t_.975),
                   hw the half-width of the reported paired t interval with n subsamples.
  slopes     M6.1  slopes of decision quality on first-attempt AUC across the 15 Junyi probe decision models with the MODELS as
                   units (OLS t interval, df 13; bootstrap over models) and across the five input means (df 3); the AUC
                   worth one seed SD (delta_dec = seed SD / |slope|) with its interval.
  seedsd     M6.2  every seed SD used for a Junyi anchored comparison: which models and inputs it pools, its df and its chi-square
                   interval.
  multiplicity M6.5 within each decision table (Table 6: Junyi; Table 7: simulated worlds; Table 8: DBE-KT22) the cells whose 95%
                   interval in seed SDs excludes zero, and how many survive Benjamini-Hochberg at 5% (normal approximation
                   p from the interval).
Output: results_r33/reanalysis.json"""
import os, sys, json, glob, collections, numpy as np
from scipy.stats import t as tdist, norm, chi2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r27_analyse import edge
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r33'; os.makedirs(OUT, exist_ok=True)
jl = lambda p: json.load(open(p))
res = {}


def tci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); se = x.std(ddof=1) / np.sqrt(n); h = tdist.ppf(0.975, n - 1) * se
    return dict(mean=float(m), lo=float(m - h), hi=float(m + h), n=n, se=float(se))


# ---------------------------------------------------------------- hundred
R = {}
for p in glob.glob(f'{REPO}/runs_r13/*__f100__*.json') + glob.glob(f'{REPO}/runs_r14/*__f100__*.json'):
    d = jl(p)
    if d.get('budget') == 'steps': R[(d['data'], d['cond'], d.get('rep', 0))] = d
H = {}
for col in ('test_auc_first', 'test_auc'):
    M = collections.defaultdict(dict)
    for (c, cond, rep), v in R.items():
        if cond == 'support' and (c, 'empty', rep) in R: M[c][rep] = v[col] - R[(c, 'empty', rep)][col]
    corp = sorted(c for c in M if len(M[c]) == 3); X = np.array([[M[c][s] for s in range(3)] for c in corp])   # corpora x seeds
    rng = np.random.default_rng(0); B = []
    for _ in range(4000):
        ci = rng.integers(0, len(corp), len(corp)); si = rng.integers(0, 3, 3); B.append(X[np.ix_(ci, si)].mean())
    H[col] = dict(corpora=corp, matrix=X.tolist(), mean=float(X.mean()), t_over_corpus_means=tci(X.mean(1)), t_over_seed_means=tci(X.mean(0)),
                  crossed_bootstrap=[float(np.quantile(B, 0.025)), float(np.quantile(B, 0.975))])
res['hundred'] = H

# ---------------------------------------------------------------- batch
W = ('junyi_c2t_a0', 'junyi_c2t_a0p64', 'junyi_c2t_a2p13'); E = {}
for w in W:
    E[w] = {**edge(f'{REPO}/runs_r27/cmpc2', w, 10, 'map_emb', 'map_dp_emb', range(4)), **edge(f'{REPO}/runs_r31/cmpc', w, 10, 'map_emb', 'map_dp_emb', range(4, 10))}
bt = {}
for lab, subs in (('first (0-3)', range(4)), ('later (4-9)', range(4, 10)), ('all (0-9)', range(10))):
    bt[lab] = {w: tci([E[w][s][0] for s in subs]) for w in W}
    for w in W[1:]: bt[lab][f'{w} - a0'] = tci([E[w][s][0] - E['junyi_c2t_a0'][s][0] for s in subs])
inter = {}
for w in W[1:]:
    a = np.array([E[w][s][0] - E['junyi_c2t_a0'][s][0] for s in range(4)]); b = np.array([E[w][s][0] - E['junyi_c2t_a0'][s][0] for s in range(4, 10)])
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); se = np.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = b.mean() - a.mean(); h = tdist.ppf(0.975, df) * se; inter[w] = dict(later_minus_first=float(d), lo=float(d - h), hi=float(d + h), df=float(df))
# batch effect on the level (pooled over strengths, two-way: strength + batch)
lev = {lab: tci([np.mean([E[w][s][0] for w in W]) for s in subs]) for lab, subs in (('first (0-3)', range(4)), ('later (4-9)', range(4, 10)))}
res['batch'] = dict(per_sub={w: {int(s): E[w][s][0] for s in sorted(E[w])} for w in W}, by_batch=bt, interaction_change=inter, level_over_strengths=lev,
                    note='same scripts and commands (r24_controls.py, r27_controls.py; frac 0.1; seed = sub), same generated corpora; batches differ only in the subsamples of training learners (12345 + sub). Reproduction: runs_r33/repro')
rp = {}
for s, d in ((0, 'runs_r27/cmpc2'), (5, 'runs_r31/cmpc')):
    a = f'{REPO}/{d}/junyi_c2t_a0__f10__s{s}__map_emb__steps.json'; b = f'{REPO}/runs_r33/repro/junyi_c2t_a0__f10__s{s}__map_emb__steps.json'
    if os.path.exists(b): rp[s] = dict(archived=jl(a)['test_auc_first'], rerun=jl(b)['test_auc_first'])
res['batch']['reproduction'] = rp

# ---------------------------------------------------------------- mde
def mde_from(ci):
    n = ci['n']; hw = (ci['hi'] - ci['lo']) / 2; return float(hw * (1 + tdist.ppf(0.80, n - 1) / tdist.ppf(0.975, n - 1)))
C28 = jl(f'{REPO}/results_r28/controls_r28.json')['paired']; C29 = jl(f'{REPO}/results_r29/controls_r29.json')['paired']
C31 = jl(f'{REPO}/results_r31/controls_r31.json')['junyi_paired']; C30 = jl(f'{REPO}/results_r30/orientation.json')['paired']
mde = {}
for src, D in (('r31 Junyi (10 subsamples)', C31), ('r28 (4 subsamples)', C28), ('r29 learning-level (5 subsamples)', C29), ('r30 orientation (5 subsamples)', C30)):
    for k, v in D.items():
        for part in ('pooled', 'within_kc'):
            ci = v[part]; mde[f'{src} | {k} | {part}'] = dict(mean=ci['mean'], lo=ci['lo'], hi=ci['hi'], n=ci['n'], mde=mde_from(ci))
res['mde'] = mde

# ---------------------------------------------------------------- slopes
D = jl(f'{REPO}/results_r29/decision_junyi_r29.json'); conds = ('empty', 'support_emb', 'dp_emb', 'map_emb', 'map_dp_emb'); SL = {}
for jn in ('papfa_0', 'papfa_1', 'papfa_6', 'neural'):
    for rule in ('gain', 'target'):
        F = D[jn][rule]['families']['probe']; sd = F['seed_sd']
        x = np.array([D['auc_first'][f'{c}|{r}'] for c in conds for r in range(3)]); y = np.array([F['means'][f'{c}|none|{r}'] for c in conds for r in range(3)])
        out = {}
        for lab, xx, yy in (('15 models', x, y), ('5 input means', x.reshape(5, 3).mean(1), y.reshape(5, 3).mean(1))):
            n = len(xx); b, a = np.polyfit(xx, yy, 1); r_ = yy - (a + b * xx); se = np.sqrt(r_.var(ddof=2) * n / (n - 2) / ((xx - xx.mean()) ** 2).sum()) if False else np.sqrt((r_ ** 2).sum() / (n - 2) / ((xx - xx.mean()) ** 2).sum())
            h = tdist.ppf(0.975, n - 2) * se; lo, hi = b - h, b + h
            rng = np.random.default_rng(1); bb = []
            for _ in range(4000):
                i = rng.integers(0, n, n)
                if np.ptp(xx[i]) > 0: bb.append(np.polyfit(xx[i], yy[i], 1)[0])
            blo, bhi = np.quantile(bb, [0.025, 0.975])
            dd = lambda s_lo, s_hi: [float(sd / max(abs(s_lo), abs(s_hi))), (float(sd / min(abs(s_lo), abs(s_hi))) if s_lo * s_hi > 0 else None)]
            out[lab] = dict(slope=float(b), se=float(se), t_ci=[float(lo), float(hi)], boot_ci=[float(blo), float(bhi)], delta=float(sd / abs(b)),
                            delta_t_ci=dd(lo, hi), delta_boot_ci=dd(blo, bhi))
        SL[f'{jn}|{rule}'] = dict(seed_sd=sd, **out)
res['slopes'] = SL

# ---------------------------------------------------------------- seed SDs of the anchored tracer
F = D['papfa_1']['gain']['families']['anchored']; ns = {'anc_empty': 10, 'anc_support_emb': 3, 'anc_dp_emb': 3, 'anc_map_emb': 10, 'anc_map_dp_emb': 10}
def pooled(jn, rule, cs):
    G = D[jn][rule]['families']['anchored']['means']
    ss = sum(np.var([G[f'{c}|none|{r}'] for r in range(ns[c])], ddof=1) * (ns[c] - 1) for c in cs); df = sum(ns[c] - 1 for c in cs); sd = np.sqrt(ss / df)
    return dict(inputs=list(cs), df=int(df), sd=float(sd), chi2_ci=[float(sd * np.sqrt(df / chi2.ppf(0.975, df))), float(sd * np.sqrt(df / chi2.ppf(0.025, df)))])
SS = {}
for jn in ('papfa_0', 'papfa_1'):
    SS[jn] = {'Table 6 (all five inputs)': pooled(jn, 'gain', tuple(ns)), 'ten-seed inputs (empty, map, rewired map)': pooled(jn, 'gain', ('anc_empty', 'anc_map_emb', 'anc_map_dp_emb')),
              'empty and map (regularisation comparison)': pooled(jn, 'gain', ('anc_empty', 'anc_map_emb'))}
A3 = jl(f'{REPO}/results_r31/ancreg.json') if os.path.exists(f'{REPO}/results_r31/ancreg.json') else {}
SS['note'] = ('Table S29.5 of earlier versions (0.0241 / 0.0264) pooled the 15 anchored models of release 14.0.0 (three seeds per input) and gave '
              'learner-bootstrap intervals of the seed SD; it is superseded by the chi-square intervals here. S31.3 (0.0222 / 0.0243) pooled '
              'empty and map, ten seeds each, from the regularisation run set.')
res['seed_sd'] = SS

# ---------------------------------------------------------------- multiplicity
def bh(ps, q=0.05):
    ps = np.asarray(ps); m = len(ps); o = np.argsort(ps); thr = q * np.arange(1, m + 1) / m; ok = ps[o] <= thr
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0; return int(k)
def cells(effs):
    out = []
    for e in effs:
        lo, hi, m = e['sd_lo'], e['sd_hi'], e['in_seed_sd']; se = (hi - lo) / (2 * 1.96)
        if se > 0: out.append((lo > 0 or hi < 0, 2 * (1 - norm.cdf(abs(m) / se))))
    return out
T = {}
J = [e for jn in ('papfa_0', 'papfa_1', 'papfa_6', 'neural') for rule in ('gain', 'target') for fam in ('probe', 'anchored') for e in D[jn][rule]['families'][fam]['effects'].values()]
T['Table 6 (Junyi)'] = J
S7 = []
for p in (f'{REPO}/results_r30/simdec.json', f'{REPO}/results_r31/simdec_pfa.json'):
    X = jl(p)
    for jn in ('true', 'papfa_0', 'papfa_1', 'neural'):
        for rule in ('gain', 'target'):
            for fam in ('probe', 'anchored'): S7 += list(X['judges'][jn][rule]['families'][fam]['effects'].values())
T['Table 7 (simulated worlds)'] = S7
X = jl(f'{REPO}/results_r32/dbe_ladder.json')
T['Table 8 (DBE-KT22)'] = [e for jn in X['judges'] for rule in ('gain', 'target') for fam in X['judges'][jn][rule]['families'] for e in X['judges'][jn][rule]['families'][fam]['effects'].values()]
MU = {}
for k, effs in T.items():
    c = cells(effs); n = len(c); r = sum(x[0] for x in c); s = bh([x[1] for x in c])
    MU[k] = dict(cells=n, resolved=int(r), expected_by_chance=round(0.05 * n, 1), survive_bh=s)
for lab, c in (('Junyi subsample 0 (release 19)', 'junyi_s0'), ('Junyi subsample 1 (release 19)', 'junyi_s1'), ('DBE-KT22 (release 19)', 'dbe_kt22_s0'), ('DBE-KT22 subsample 1 (release 19)', 'dbe_kt22_s1')):
    lp = f'{OUT}/ladder_{c}.json'
    if not os.path.exists(lp): continue
    LD = jl(lp)['judges']
    c_ = cells([e for jn in LD for rule in ('gain', 'target') for fam in LD[jn][rule]['families'].values() for e in fam['effects'].values()])
    MU[lab] = dict(cells=len(c_), resolved=int(sum(x[0] for x in c_)), expected_by_chance=round(0.05 * len(c_), 1), survive_bh=bh([x[1] for x in c_]))
res['multiplicity'] = MU

json.dump(res, open(f'{OUT}/reanalysis.json', 'w'), indent=1)
f4 = lambda d: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}
print('hundred', {c: (round(H[c]['mean'], 4), f4(H[c]['t_over_seed_means']), [round(x, 4) for x in H[c]['crossed_bootstrap']]) for c in H})
print('batch', json.dumps({lab: {w: (round(v['mean'], 4), round(v['lo'], 4), round(v['hi'], 4)) for w, v in d.items()} for lab, d in bt.items()}, indent=0))
print('interaction', {w: f4(v) for w, v in inter.items()}, 'repro', rp)
print('mde', {k: round(v['mde'], 4) for k, v in mde.items() if 'pooled' in k})
print('slopes', {k: (round(v['15 models']['slope'], 2), [round(x, 2) for x in v['15 models']['t_ci']], [round(x, 2) for x in v['15 models']['boot_ci']], [None if x is None else round(x, 4) for x in v['15 models']['delta_t_ci']], round(v['5 input means']['slope'], 2), [round(x, 2) for x in v['5 input means']['t_ci']]) for k, v in SL.items()})
print('seedsd', {jn: {k: (round(v['sd'], 4), v['df'], [round(x, 4) for x in v['chi2_ci']]) for k, v in SS[jn].items()} for jn in ('papfa_0', 'papfa_1')})
print('multiplicity', MU)
