"""Release 38.0.0 (Computers & Education revision, R1): re-analyses of archived outputs, no new training.

Sections (each writes one key of results_r38/ce_r1.json; tables also as CSV):
  cells       M6  every cell of the four decision ladders (Junyi s0/s1, DBE-KT22 s0/s1) and of the two simulated worlds, with
                  its unadjusted 95% interval in seed SDs, a normal-approximation p value from that interval (as in
                  r33_reanalysis.py), a Benjamini-Hochberg flag at 5% within its analysis, and whether it is CREDITED: same
                  sign and BH-significant under at least one logistic judge AND under at least one neural judge, and no
                  BH-significant cell of the opposite sign under any judge.
  gate_gain   M4  the passed gate on the authored map against no gate and against null gates, under the gain rule, every judge.
  dbe_rel_dp  M4  DBE-KT22: relations (oriented, undirected) against their own rewiring under every judge.
  d80         M5  d80 of the crediting criterion (r33_sensitivity.py) with (a) a bootstrap over the contrasts of the positive
                  control (2,000 draws) and (b) the joint detection probability under a bivariate normal with the correlation
                  of the logistic and neural judges' calibration residuals, instead of independence.
  example     M1  a decision point on Junyi at which two trainings of the same empty-graph probe (seeds 0 and 100, first-attempt
                  AUC 0.7829 and 0.7827) choose different KCs under the target rule, and agreement rates over all 1,190 points
                  (candidate dumps of release 5.0.0, runs_r13/junyi__f25__s0__*_cand.npz).
  units       M3  the decision effects of Section 4.3 in absolute units: under the gain rule, expected additional correct
                  first attempts summed over all KCs per 100 practice decisions; under the target rule, percentage points of
                  distance from tau.
Output: results_r38/ce_r1.json, results_r38/cells.csv, results_r38/gate_gain.csv, results_r38/dbe_rel_dp.csv"""
import os, json, csv, numpy as np
from scipy.stats import norm, multivariate_normal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f'{REPO}/results_r38'; os.makedirs(OUT, exist_ok=True)
jl = lambda p: json.load(open(p))
LOGISTIC = ('papfa_0', 'papfa_1', 'papfa_6', 'papfaout_0', 'papfaout_1', 'papfaout_6')
NEURAL = ('nn_empty', 'nn_auth', 'nn_authdp', 'nn_sym', 'neural')
res = {}


def pval(e):
    se = (e['sd_hi'] - e['sd_lo']) / (2 * 1.96)
    return 2 * (1 - norm.cdf(abs(e['in_seed_sd']) / se)) if se > 0 else 1.0


def bh_flags(ps, q=0.05):
    ps = np.asarray(ps); m = len(ps); o = np.argsort(ps); ok = ps[o] <= q * np.arange(1, m + 1) / m
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0; f = np.zeros(m, bool); f[o[:k]] = True; return f


# ---------------------------------------------------------------- cells (M6)
ANALYSES = {'junyi_s0': f'{REPO}/results_r33/ladder_junyi_s0.json', 'junyi_s1': f'{REPO}/results_r33/ladder_junyi_s1.json',
            'dbe_kt22_s0': f'{REPO}/results_r33/ladder_dbe_kt22_s0.json', 'dbe_kt22_s1': f'{REPO}/results_r33/ladder_dbe_kt22_s1.json',
            'sim_dbe_mix': f'{REPO}/results_r30/simdec.json', 'sim_pfa_mix': f'{REPO}/results_r31/simdec_pfa.json'}
rows = []; summary = {}
for an, p in ANALYSES.items():
    J = jl(p)['judges']; cur = []
    for jn, jd in J.items():
        kind = 'truth' if jn.startswith('true') else ('logistic' if jn in LOGISTIC else 'neural')
        for rule, rd in jd.items():
            for fam, fd in rd['families'].items():
                for c, e in fd['effects'].items():
                    cur.append(dict(analysis=an, judge=jn, kind=kind, rule=rule, family=fam, contrast=c, abs=e['mean'], abs_lo=e['lo'], abs_hi=e['hi'],
                                    relative=e['relative'], seed_sd=e['in_seed_sd'], sd_lo=e['sd_lo'], sd_hi=e['sd_hi'],
                                    resolved=bool(e['sd_lo'] > 0 or e['sd_hi'] < 0), p=pval(e)))
    offline = [r for r in cur if r['kind'] != 'truth']
    for r, f in zip(offline, bh_flags([r['p'] for r in offline])): r['bh'] = bool(f)
    truth = [r for r in cur if r['kind'] == 'truth']
    for r, f in zip(truth, bh_flags([r['p'] for r in truth]) if truth else []): r['bh'] = bool(f)
    key = lambda r: (r['rule'], r['family'], r['contrast'])
    for r in cur:
        if r['kind'] == 'truth': r['credited'] = None; continue
        same = [x for x in offline if key(x) == key(r)]
        cred = lambda kind, s: any(x['kind'] == kind and x['bh'] and np.sign(x['seed_sd']) == s for x in same)
        s = np.sign(r['seed_sd']); r['credited'] = bool(r['bh'] and cred('logistic', s) and cred('neural', s) and not cred('logistic', -s) and not cred('neural', -s))
    keys = sorted({key(r) for r in offline})
    cred_keys = [k for k in keys if any(r['credited'] for r in offline if key(r) == k)]
    summary[an] = dict(cells=len(offline), resolved=sum(r['resolved'] for r in offline), survive_bh=sum(r['bh'] for r in offline),
                       contrasts=len(keys), credited_contrasts=[dict(rule=k[0], family=k[1], contrast=k[2],
                       direction='worse' if np.mean([r['seed_sd'] for r in offline if key(r) == k and r['credited']]) > 0 else 'better',
                       seed_sd_range=[round(min(r['seed_sd'] for r in offline if key(r) == k and r['credited']), 2),
                                      round(max(r['seed_sd'] for r in offline if key(r) == k and r['credited']), 2)]) for k in cred_keys])
    rows += cur
with open(f'{OUT}/cells.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); [w.writerow(r) for r in rows]
res['cells_summary'] = summary

# ---------------------------------------------------------------- gate under the gain rule (M4)
G = []
for an in ('junyi_s0', 'junyi_s1', 'dbe_kt22_s0', 'dbe_kt22_s1'):
    for r in rows:
        if r['analysis'] == an and r['rule'] == 'gain' and r['contrast'].startswith('gate auth'):
            G.append({k: r[k] for k in ('analysis', 'judge', 'kind', 'family', 'contrast', 'abs', 'relative', 'seed_sd', 'sd_lo', 'sd_hi', 'resolved', 'bh', 'credited')})
with open(f'{OUT}/gate_gain.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(G[0])); w.writeheader(); [w.writerow(r) for r in G]
gs = {}
for an in ('junyi_s0', 'junyi_s1'):
    for fam in ('probe', 'anchored'):
        sel = [r for r in G if r['analysis'] == an and r['family'] == fam and r['contrast'] == 'gate auth - none (control)']
        gs[f'{an}|{fam}'] = {r['judge']: (round(r['relative'], 3), round(r['seed_sd'], 2), r['resolved'], r['bh'], r['credited']) for r in sel}
res['gate_gain_none'] = gs
# the gate against null gates under the gain rule (is the harm specific to the map?)
gn = {}
for an in ('junyi_s0', 'junyi_s1'):
    for fam in ('probe', 'anchored'):
        for c in ('gate auth - roots (control)', 'gate auth - dp (control)', 'gate auth - random (control)'):
            sel = [r for r in G if r['analysis'] == an and r['family'] == fam and r['contrast'] == c]
            gn[f'{an}|{fam}|{c}'] = dict(resolved=sum(r['resolved'] for r in sel), of=len(sel), bh=sum(r['bh'] for r in sel),
                                         range_sd=[round(min(r['seed_sd'] for r in sel), 2), round(max(r['seed_sd'] for r in sel), 2)])
res['gate_gain_null'] = gn

# ---------------------------------------------------------------- DBE-KT22 relations against their rewiring (M4)
D = [r for r in rows if r['analysis'].startswith('dbe') and r['contrast'] == 'input auth - rewired']
with open(f'{OUT}/dbe_rel_dp.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(D[0])); w.writeheader(); [w.writerow(r) for r in D]
res['dbe_rel_dp'] = {f"{r['analysis']}|{r['family']}|{r['rule']}|{r['judge']}": (round(r['seed_sd'], 2), round(r['sd_lo'], 2), round(r['sd_hi'], 2), r['resolved'], r['bh'], r['credited']) for r in D}

# ---------------------------------------------------------------- d80 with uncertainty and correlated judges (M5)
S = jl(f'{REPO}/results_r33/sensitivity.json'); dgrid = np.linspace(0, 20, 2001); rb = np.random.default_rng(0)


def calib(zt, zj):
    b1, b0 = np.polyfit(zt, zj, 1); e = zj - (b0 + b1 * zt); return b0, b1, float(np.std(e, ddof=2)), e


def d80_of(P): return float(dgrid[np.argmax(P >= 0.8)]) if (P >= 0.8).any() else None


DD = {}
for wld, rules in S.items():
    for rule, R in rules.items():
        rw = R['rows']; zt = np.array([r['true'] for r in rw])
        for lj in ('papfa_0', 'papfa_1'):
            zl = np.array([r[lj] for r in rw]); zn = np.array([r['neural'] for r in rw])
            sel = np.median([r[lj + '_hw'] for r in rw]) / 1.96; sen = np.median([r['neural_hw'] for r in rw]) / 1.96

            def joint(zt, zl, zn, rho_on=True):
                b0l, b1l, sl, el = calib(zt, zl); b0n, b1n, sn, en = calib(zt, zn)
                rho = float(np.corrcoef(el, en)[0, 1]) if rho_on else 0.0
                ml = (b0l + b1l * dgrid - 1.96 * sel) / sl; mn = (b0n + b1n * dgrid - 1.96 * sen) / sn   # P = Phi(m)
                if not rho_on: return norm.cdf(ml) * norm.cdf(mn), rho
                cov = [[1, rho], [rho, 1]]
                P = np.array([multivariate_normal.cdf([a, b], mean=[0, 0], cov=cov) for a, b in zip(ml[::10], mn[::10])])
                return np.interp(dgrid, dgrid[::10], P), rho
            Pind, _ = joint(zt, zl, zn, False); Pcor, rho = joint(zt, zl, zn, True)
            boots = []
            for _ in range(2000):
                ii = rb.integers(0, len(rw), len(rw))
                if np.ptp(zt[ii]) == 0: continue
                Pb, _ = joint(zt[ii], zl[ii], zn[ii], False); boots.append(d80_of(Pb))
            fin = [b for b in boots if b is not None]
            DD[f'{wld}|{rule}|{lj}+neural'] = dict(contrasts=len(rw), d80_independent=d80_of(Pind), d80_correlated=d80_of(Pcor), residual_corr=round(rho, 3),
                                                  boot_share_finite=round(len(fin) / len(boots), 3),
                                                  boot_d80_95=[round(float(np.quantile(fin, .025)), 2), round(float(np.quantile(fin, .975)), 2)] if len(fin) > 50 else None,
                                                  boot_d80_median=round(float(np.median(fin)), 2) if fin else None)
res['d80'] = DD

# ---------------------------------------------------------------- worked example (M1)
TAU = 0.65; base = f'{REPO}/runs_r13/junyi__f25__s0__'
A = np.load(base + 'empty__steps_cand.npz'); B = np.load(base + 'empty__rep1__steps_cand.npz'); Cg = np.load(base + 'support_emb__steps_cand.npz')
auc = {c: jl(base + c + '__steps.json')['test_auc_first'] for c in ('empty', 'empty__rep1', 'support_emb')}
seen = A['seen']; assert (seen == B['seen']).all()
pa, pb, pc = (x['score'].astype(float) for x in (A, B, Cg))
agree_ab = []; agree_ac = []; cand_n = []; ex = None
for i in range(seen.shape[0]):
    for l in range(seen.shape[1]):
        idx = np.flatnonzero(~seen[i, l])
        if len(idx) < 2 or np.isnan(pa[i, l, idx]).any(): continue
        ka = idx[np.argmin(np.abs(pa[i, l, idx] - TAU))]; kb = idx[np.argmin(np.abs(pb[i, l, idx] - TAU))]; kc = idx[np.argmin(np.abs(pc[i, l, idx] - TAU))]
        agree_ab.append(ka == kb); agree_ac.append(ka == kc); cand_n.append(len(idx))
        if ex is None and ka != kb and int(A['t'][l]) == 50:
            ex = dict(learner=i, position=int(A['t'][l]) + 1, candidates=len(idx), seed0_choice=int(ka), seed100_choice=int(kb),
                      seed0_p=[round(pa[i, l, ka], 3), round(pa[i, l, kb], 3)], seed100_p=[round(pb[i, l, ka], 3), round(pb[i, l, kb], 3)],
                      rank_of_seed0_choice_under_seed100=int((np.abs(pb[i, l, idx] - TAU) < abs(pb[i, l, ka] - TAU)).sum()) + 1)
res['example'] = dict(auc_first=auc, points=len(agree_ab), agree_seed0_seed100=round(float(np.mean(agree_ab)), 3),
                      agree_empty_graph=round(float(np.mean(agree_ac)), 3), median_candidates=float(np.median(cand_n)), example=ex)

# ---------------------------------------------------------------- absolute units (M3)
U = {}
for r in rows:
    if r['analysis'] in ('junyi_s0', 'junyi_s1', 'dbe_kt22_s0') and r['contrast'] in ('input auth - empty', 'input auth - rewired', 'gate auth - none (control)', 'gate auth - roots (control)'):
        k = f"{r['analysis']}|{r['family']}|{r['rule']}|{r['contrast']}"
        U.setdefault(k, []).append((r['judge'], round(100 * r['abs'], 2), round(100 * r['abs_lo'], 2), round(100 * r['abs_hi'], 2), round(r['seed_sd'], 2)))
res['units_per100'] = U
res['units_note'] = ('gain rule: shortfall x 100 = expected correct first attempts, summed over all KCs, lost per 100 decisions relative to the '
                     "judge's best candidate; target rule: regret x 100 = percentage points of distance from tau.")
json.dump(res, open(f'{OUT}/ce_r1.json', 'w'), indent=1, default=float)
print(json.dumps({k: res[k] for k in ('cells_summary', 'gate_gain_none', 'gate_gain_null', 'd80', 'example')}, indent=1, default=float))
