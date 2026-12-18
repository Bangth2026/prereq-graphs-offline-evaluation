"""Release 18.0.0: the decision ladder on DBE-KT22 with two families of decision models (the probe
of release 14.0.0 and GKT of Nakagawa et al. 2019) and four judges (PA-PFA fitted with the
oriented relations at alpha = 0, 1, 6, and a neural judge: the empty-graph probe trained on the training learners outside
the decision models' subsample). Effects of the relations as tracer input (auth - empty, auth - rewired) and as gate
(passed gate - none, passed gate - roots) per family, absolute, relative and in seed SDs (two-level bootstrap with the
chi-square draw of the seed SD); learner-independent anchors; share of the judges' values explained by KC.
Output: results_r32/dbe_ladder.json"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import chi2
from r5_controls import load, rewire, FKGKT3
import r13_controls as R13, r28_decision as D8, r32_gkt as G32
from r26_papfa_dec import state, judge
from r27_controls import fit_reference
from train import seqs
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r32'; os.makedirs(OUT, exist_ok=True); TAU = 0.65
D8.CACHE = f'{ROOT}/results_r28/dec_scores'
P, frac, fams, dirs = D8.cfg('dbe_kt22'); Ks = len(P['beta']); df = load('dbe_kt22', frac, 0); K = int(df.kc.max()) + 1
q, r, _ = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q)); qq = q.numpy(); rn = r.numpy(); qn = np.where(qq >= K, Ks, qq)
FAM = {'probe': list(fams['probe']), 'gkt': ['gkt_empty', 'gkt_auth', 'gkt_authdp']}
M = {}; AUC = {}
for c in FAM['probe']:
    for rep in range(3): Pm, Dm, tag, base = D8.model_scores('dbe_kt22', frac, c, rep, q, r, K, n, dirs); M[(c, rep)] = (Pm, Dm); AUC[f'{c}|{rep}'] = D8.first_auc(base)
Aauth = G32.auth_graph('dbe_kt22', df, K)
for c in FAM['gkt']:
    A = np.zeros((K, K), np.float32) if c == 'gkt_empty' else (Aauth if c == 'gkt_auth' else rewire(Aauth, seed=1000)[0].astype(np.float32))
    for rep in range(3):
        base = f'{ROOT}/runs_r32/gkt/dbe_kt22__f50__s0__{c}' + (f'__rep{rep}' if rep else '') + '__steps'; cp = f'{OUT}/gkt_scores_dbe_{c}_{rep}.npz'
        if os.path.exists(cp): z = np.load(cp); Pm, Dm = z['P'], z['D']
        else: Pm, Dm = G32.gkt_scores(G32.load_gkt(base, A), q, r, K, n); np.savez_compressed(cp, P=Pm, D=Dm)
        M[(c, rep)] = (Pm, Dm); AUC[f'{c}|{rep}'] = D8.first_auc(base)
M[('reference', 0)] = D8.scores(fit_reference(df, K), q, r, K, n, 'ref')
sd_ = torch.load(f'{ROOT}/runs_r32/judge/dbe_kt22__f51__s0__empty__steps.pt'); Kj = sd_['base.E.weight'].shape[0] - 1
mj = FKGKT3(Kj, np.zeros((Kj, Kj), np.float32), recency=False); mj.load_state_dict(sd_); mj.eval()
PJn, DJn = D8.scores(mj, torch.where(q >= K, torch.full_like(q, Kj), q), r, Kj, n, False); PJn, DJn = PJn[..., :K], DJn[..., :K]
seen = np.zeros((n, len(R13.DUMP_T), K), bool)
for i in range(n):
    for l, t in enumerate(R13.DUMP_T):
        h = qq[i, :t + 1]; seen[i, l, h[h < K]] = True
ok = ~np.isnan(PJn[..., 0])
for v in M.values(): ok &= ~np.isnan(v[0][..., 0])
pts = [(i, l) for i, l in zip(*np.nonzero(((~seen).sum(2) >= 2) & ok))]; grp = np.array([i for i, _ in pts])
ug, gi = np.unique(grp, return_inverse=True); NG = len(ug); cnt = np.bincount(gi, minlength=NG)
Ab = (P['A'] > 0)[:K, :K]; roots = ~Ab.any(0)
tr = df[df.split == 'train']; kr = tr.groupby('kc').correct.mean().reindex(range(K)).fillna(tr.correct.mean()).values
JV = {}; G = {}
for i, l in pts:
    s, f, last, att = state(qn[i], rn[i], R13.DUMP_T[l], Ks); passed = None
    for a in (0.0, 1.0, 6.0):
        p_, V_, ps = judge(P, a, s, f, last, att); JV[(f'papfa_{int(a)}', i, l)] = (p_[:K], V_[:K]); passed = ps[:K]
    JV[('neural', i, l)] = (PJn[i, l], DJn[i, l])
    idx = np.flatnonzero(~seen[i, l]); om = ~((Ab[:, idx] & ~passed[:, None]).any(0))
    G[(i, l)] = dict(none=idx, auth=idx[om] if om.any() else idx, roots=idx[roots[idx]] if roots[idx].any() else idx)
out = dict(points=len(pts), learners=NG, auc_first=AUC, judges={}, kc_share={})
for jn in ('papfa_0', 'papfa_1', 'papfa_6', 'neural'):
    for comp, nm in ((1, 'V'), (0, 'P')):
        vv = np.concatenate([JV[(jn, i, l)][comp][G[(i, l)]['none']] for i, l in pts]); vk = np.concatenate([G[(i, l)]['none'] for i, l in pts])
        km = np.bincount(vk, weights=vv, minlength=K) / np.maximum(np.bincount(vk, minlength=K), 1); out['kc_share'][f'{jn}|{nm}'] = float(1 - ((vv - km[vk]) ** 2).sum() / ((vv - vv.mean()) ** 2).sum())
    R = {}
    for rule in ('gain', 'target'):
        def loss(i, l, k):
            Pj, Vj = JV[(jn, i, l)]; idx = G[(i, l)]['none']
            return abs(Pj[k] - TAU) - np.abs(Pj[idx] - TAU).min() if rule == 'target' else Vj[idx].max() - Vj[k]
        pick = lambda Pm, Dm, i, l, c_: c_[np.argmin(np.abs(Pm[i, l, c_] - TAU))] if rule == 'target' else c_[np.argmax(Dm[i, l, c_])]
        Q = {(key, g): np.array([loss(i, l, pick(Pm, Dm, i, l, G[(i, l)][g])) for i, l in pts]) for key, (Pm, Dm) in M.items() for g in ('none', 'auth', 'roots')}
        anchors = dict(random=float(np.mean([np.mean([loss(i, l, k) for k in G[(i, l)]['none']]) for i, l in pts])),
                       kc_rate_rule=float(np.mean([loss(i, l, G[(i, l)]['none'][np.argmin(np.abs(kr[G[(i, l)]['none']] - TAU))]) for i, l in pts])),
                       easiest=float(np.mean([loss(i, l, G[(i, l)]['none'][np.argmax(kr[G[(i, l)]['none']])]) for i, l in pts])),
                       largest_gamma=float(np.mean([loss(i, l, G[(i, l)]['none'][np.argmax(P['gam'][:K][G[(i, l)]['none']])]) for i, l in pts])),
                       reference=float(Q[(('reference', 0), 'none')].mean()))
        GS = {k_: np.bincount(gi, weights=v, minlength=NG) for k_, v in Q.items()}
        res = dict(anchors=anchors, families={})
        for fam, cl in FAM.items():
            ctrl, au, dp = cl; means = {f'{c}|{g}|{x}': float(Q[((c, x), g)].mean()) for c in cl for x in range(3) for g in ('none', 'auth', 'roots')}
            dfree = 6; sd = float(np.sqrt(sum(np.var([means[f'{c}|none|{x}'] for x in range(3)], ddof=1) * 2 for c in cl) / dfree))
            base_loss = float(np.mean([means[f'{ctrl}|none|{x}'] for x in range(3)]))
            comps = {'input auth - empty': ((au, 'none'), (ctrl, 'none')), 'input auth - rewired': ((au, 'none'), (dp, 'none')),
                     'gate auth - none (control)': ((ctrl, 'auth'), (ctrl, 'none')), 'gate auth - roots (control)': ((ctrl, 'auth'), (ctrl, 'roots'))}
            rb = np.random.default_rng(0); E = {}
            for k_, (a_, b_) in comps.items():
                bo = []; bs = []
                for _ in range(2000):
                    ii = rb.integers(0, NG, NG); cc = cnt[ii].sum(); s_ = sd * np.sqrt(dfree / rb.chisquare(dfree))
                    e = np.mean([GS[((a_[0], x), a_[1])][ii].sum() / cc for x in rb.integers(0, 3, 3)]) - np.mean([GS[((b_[0], x), b_[1])][ii].sum() / cc for x in rb.integers(0, 3, 3)])
                    bo.append(e); bs.append(e / s_)
                m_ = np.mean([means[f'{a_[0]}|{a_[1]}|{x}'] for x in range(3)]) - np.mean([means[f'{b_[0]}|{b_[1]}|{x}'] for x in range(3)])
                E[k_] = dict(mean=float(m_), lo=float(np.quantile(bo, .025)), hi=float(np.quantile(bo, .975)), relative=float(m_ / base_loss), in_seed_sd=float(m_ / sd), sd_lo=float(np.quantile(bs, .025)), sd_hi=float(np.quantile(bs, .975)))
            res['families'][fam] = dict(means=means, seed_sd=sd, control_loss=base_loss, effects=E)
        R[rule] = res
    out['judges'][jn] = R
json.dump(out, open(f'{OUT}/dbe_ladder.json', 'w'), indent=1)
for jn, R in out['judges'].items():
    for rule in ('gain', 'target'):
        print(jn, rule, {k: round(v, 4) for k, v in R[rule]['anchors'].items()})
        for fam, F in R[rule]['families'].items():
            print('  ', fam, 'ctrl', round(F['control_loss'], 4), 'sd', round(F['seed_sd'], 4), {k: (f"{100 * e['relative']:+.0f}%", round(e['in_seed_sd'], 1), round(e['sd_lo'], 1), round(e['sd_hi'], 1)) for k, e in F['effects'].items()})
print(out['kc_share'], out['auc_first'])
