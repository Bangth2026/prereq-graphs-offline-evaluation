"""Release 17.0.0 (reviewer report on V6, M6): decisions of the regularised anchored tracer on Junyi (ancreg_empty,
ancreg_map_emb; ten seeds each; residual penalty 0.1 * mean squared residual logit), beside the unregularised anchored
models (anc_empty, anc_map_emb; ten seeds each), on the 1,190 decision points of r29_decision.py: per seed, first-attempt
AUC, gain-rule shortfall and target-rule regret under PA-PFA (alpha = 0, 1, 6) and the neural judge, agreement of the
gain choice with the PFA reference's, mean absolute residual relative to the reference; per family, the seed SD and
the effect map - empty (two-level bootstrap with the chi-square draw of the seed SD).
Output: results_r31/ancreg.json"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import chi2
from r5_controls import load, FKGKT3
import r13_controls as R13, r28_decision as D8
from r27_controls import Anchored
from r26_papfa_dec import state, judge
from train import seqs
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r31'; os.makedirs(OUT, exist_ok=True); TAU = 0.65
D8.CACHE = f'{ROOT}/results_r28/dec_scores'; LG = D8.LG
P = dict(np.load(f'{ROOT}/results_r26/papfa_map.npz')); P['b0'] = float(P['b0']); Ks = len(P['beta'])
df = load('junyi', 0.25, 0); K = int(df.kc.max()) + 1; q, r, _ = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q)); qq = q.numpy(); rn = r.numpy(); qn = np.where(qq >= K, Ks, qq)
DIRS = ('runs_r29/dec_anc', 'runs_r28/dec_anc', 'runs_r27/dec', 'runs_r26/dec', 'runs_r24/dec')
z = np.load(f'{ROOT}/results_r29/judge_scores.npz'); PJn, DJn = z['P'], z['D']


def reg_scores(cond, rep):
    base = f'{ROOT}/runs_r31/ancreg/junyi__f25__s0__{cond}' + (f'__rep{rep}' if rep else '') + '__steps'
    cp = f'{OUT}/dec_scores_{cond}_{rep}.npz'
    if os.path.exists(cp): zz = np.load(cp); return zz['P'], zz['D'], base
    zr = {k: np.zeros(K) for k in ('beta', 'gam', 'rho')}; zr['w'] = np.zeros(3); zr['b0'] = 0.0
    m = Anchored(FKGKT3(K, np.zeros((K, K), np.float32), recency=False), zr, K); m.load_state_dict(torch.load(base + '.pt')); m.eval()
    Pm, Dm = D8.scores(m, q, r, K, n, True); np.savez_compressed(cp, P=Pm, D=Dm); return Pm, Dm, base


M = {}; AUC = {}
for c in ('anc_empty', 'anc_map_emb'):
    for rep in range(10):
        Pm, Dm, tag, base = D8.model_scores('junyi', 0.25, c, rep, q, r, K, n, DIRS); M[(c, rep)] = (Pm, Dm); AUC[f'{c}|{rep}'] = D8.first_auc(base)
for c in ('ancreg_empty', 'ancreg_map_emb'):
    for rep in range(10):
        Pm, Dm, base = reg_scores(c, rep); M[(c, rep)] = (Pm, Dm); AUC[f'{c}|{rep}'] = D8.first_auc(base)
zr = np.load(f'{D8.CACHE}/junyi__f25__s0__pfa_reference.npz'); Pref, Dref = zr['P'], zr['D']
seen = np.zeros((n, len(R13.DUMP_T), K), bool)
for i in range(n):
    for l, t in enumerate(R13.DUMP_T):
        h = qq[i, :t + 1]; seen[i, l, h[h < K]] = True
ok = ~np.isnan(PJn[..., 0]) & ~np.isnan(Pref[..., 0])
for v in M.values(): ok &= ~np.isnan(v[0][..., 0])
pts = [(i, l) for i, l in zip(*np.nonzero(((~seen).sum(2) >= 2) & ok))]; grp = np.array([i for i, _ in pts])
ug, gi = np.unique(grp, return_inverse=True); NG = len(ug)
JV = {}
for i, l in pts:
    s, f, last, att = state(qn[i], rn[i], R13.DUMP_T[l], Ks)
    for a in (0.0, 1.0, 6.0): p_, V_, _ = judge(P, a, s, f, last, att); JV[(f'papfa_{int(a)}', i, l)] = (p_[:K], V_[:K])
    JV[('neural', i, l)] = (PJn[i, l], DJn[i, l])
out = dict(points=len(pts), auc_first=AUC, per_seed={}, families={})
L = {}
for key, (Pm, Dm) in M.items():
    rec = {}; res_ = []; ag = []
    for i, l in pts:
        idx = np.flatnonzero(~seen[i, l]); kg = idx[np.argmax(Dm[i, l, idx])]; ag.append(kg == idx[np.argmax(Dref[i, l, idx])])
        pa = np.clip(Pm[i, l, idx], 1e-6, 1 - 1e-6); pr = np.clip(Pref[i, l, idx], 1e-6, 1 - 1e-6); res_.append(np.mean(np.abs(LG(pa) - LG(pr))) / np.mean(np.abs(LG(pr))))
    for jn in ('papfa_0', 'papfa_1', 'papfa_6', 'neural'):
        g_ = []; t_ = []
        for i, l in pts:
            idx = np.flatnonzero(~seen[i, l]); Pj, Vj = JV[(jn, i, l)]
            g_.append(Vj[idx].max() - Vj[idx[np.argmax(Dm[i, l, idx])]]); kt = idx[np.argmin(np.abs(Pm[i, l, idx] - TAU))]; t_.append(abs(Pj[kt] - TAU) - np.abs(Pj[idx] - TAU).min())
        L[(key, jn, 'gain')] = np.array(g_); L[(key, jn, 'target')] = np.array(t_); rec[jn] = dict(gain=float(np.mean(g_)), target=float(np.mean(t_)))
    rec['agree_with_reference'] = float(np.mean(ag)); rec['residual_ratio'] = float(np.mean(res_)); rec['auc_first'] = AUC[f'{key[0]}|{key[1]}']
    out['per_seed'][f'{key[0]}|{key[1]}'] = rec
cnt = np.bincount(gi, minlength=NG)
for fam, (c0, c1) in (('anchored', ('anc_empty', 'anc_map_emb')), ('regularised', ('ancreg_empty', 'ancreg_map_emb'))):
    F = {}
    for jn in ('papfa_0', 'papfa_1', 'papfa_6', 'neural'):
        for rule in ('gain', 'target'):
            mm = {c: [L[((c, s), jn, rule)].mean() for s in range(10)] for c in (c0, c1)}
            sd = float(np.sqrt((np.var(mm[c0], ddof=1) + np.var(mm[c1], ddof=1)) / 2)); d = 18
            GS = {c: [np.bincount(gi, weights=L[((c, s), jn, rule)], minlength=NG) for s in range(10)] for c in (c0, c1)}
            rb = np.random.default_rng(0); bo = []; bs = []
            for _ in range(2000):
                ii = rb.integers(0, NG, NG); cc = cnt[ii].sum(); s_ = sd * np.sqrt(d / rb.chisquare(d))
                e = np.mean([GS[c1][x][ii].sum() / cc for x in rb.integers(0, 10, 10)]) - np.mean([GS[c0][x][ii].sum() / cc for x in rb.integers(0, 10, 10)])
                bo.append(e); bs.append(e / s_)
            e = float(np.mean(mm[c1]) - np.mean(mm[c0]))
            F[f'{jn}|{rule}'] = dict(control=float(np.mean(mm[c0])), map=float(np.mean(mm[c1])), seed_sd=sd, seed_sd_ci=[float(sd * np.sqrt(d / chi2.ppf(.975, d))), float(sd * np.sqrt(d / chi2.ppf(.025, d)))],
                                     effect=e, lo=float(np.quantile(bo, .025)), hi=float(np.quantile(bo, .975)), relative=e / float(np.mean(mm[c0])), in_seed_sd=e / sd, sd_lo=float(np.quantile(bs, .025)), sd_hi=float(np.quantile(bs, .975)))
    out['families'][fam] = F
from scipy.stats import spearmanr
for fam, pre in (('anchored', 'anc_'), ('regularised', 'ancreg_')):
    ks = [k for k in out['per_seed'] if k.startswith(pre)]
    out['families'][fam]['spearman_agree_shortfall_papfa1'] = float(spearmanr([out['per_seed'][k]['agree_with_reference'] for k in ks], [out['per_seed'][k]['papfa_1']['gain'] for k in ks]).statistic)
    out['families'][fam]['agree_range'] = [min(out['per_seed'][k]['agree_with_reference'] for k in ks), max(out['per_seed'][k]['agree_with_reference'] for k in ks)]
    out['families'][fam]['gain_shortfall_range_papfa1'] = [min(out['per_seed'][k]['papfa_1']['gain'] for k in ks), max(out['per_seed'][k]['papfa_1']['gain'] for k in ks)]
    out['families'][fam]['auc_range'] = [min(out['per_seed'][k]['auc_first'] for k in ks), max(out['per_seed'][k]['auc_first'] for k in ks)]
json.dump(out, open(f'{OUT}/ancreg.json', 'w'), indent=1)
for fam, F in out['families'].items():
    print(fam, {k: v for k, v in F.items() if not isinstance(v, dict)})
    for k, v in F.items():
        if isinstance(v, dict): print('  ', k, round(v['control'], 4), round(v['map'], 4), 'sd', round(v['seed_sd'], 4), f"{100 * v['relative']:+.0f}%", round(v['in_seed_sd'], 1), round(v['sd_lo'], 1), round(v['sd_hi'], 1))
