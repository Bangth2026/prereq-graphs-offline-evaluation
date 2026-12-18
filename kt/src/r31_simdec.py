"""Release 17.0.0 (reviewer report on V6, M1): the positive control of r30_simdec.py in the GRADED world sim_pfa_mix
(r25_sim.py), with tau set to the median true success probability of the candidates at the decision points, so that
KCs sit at the target. Truth: P_T = the world's graded success probability; V_T(k) = expected one-step rise of P_T on k
(over the answer y ~ P_T(k)); with successors, plus the expected rise of the successors' one-step gain through f.
Otherwise as r30_simdec.py, which describes sim_dbe_mix, where the true graph G* is known to matter (learning a KC is slowed by unmastered prerequisites).

The offline ladder of the article is run unchanged on the world's logs:
  decision models  probe (empty, G*, DP(G*); three seeds), anchored tracer (anc_empty, anc_true_emb, anc_true_dp_emb;
                   five seeds), the PFA reference alone, and learner-independent policies (easiest KC, largest fitted
                   practice slope, KC-rate rule, random choice), all trained on subsample 0 of 25% of the training learners
  gates            none, passed gate on G*, on DP(G*), roots of G*, random / easy / difficulty-matched gates of the
                   same size, and the oracle gate on true mastery of the prerequisites
  judges           PA-PFA fitted with G* on the training learners at alpha = 0 and 1, the neural judge (the empty-graph
                   probe trained on the 75% of training learners outside subsample 0), and the TRUE judge: the world's
                   hidden state at each decision point, replayed with the generating random numbers.
                   True gain V_T(k) = 0 if k is mastered, else (1 - s_k - g_k) * min(1, l_k a_u (RHO + (1 - RHO) f_k)),
                   the expected one-step increase of the true success probability on k (f_k: share of k's true
                   prerequisites mastered); true success P_T(k) = 1 - s_k if mastered, else g_k.
Output: results_r30/simdec.json with, per judge and rule: anchors, mean losses of every policy, effects of G* as input
and as gate (absolute, relative, seed SDs with chi-square draw), and per offline judge the Spearman correlation of its
policy ranking with the true judge's; and the conjunctive verdict of the ladder.
"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import chi2, spearmanr
from r5_controls import load, rewire, FKGKT3
import r13_controls as R13, r14_controls as R14, r20_sim as S, r22_sim as MX, r20_controls as R20, r25_sim as R25
import r26_papfa as PA
from r26_papfa_dec import state, judge
from r27_controls import fit_reference
import r28_decision as D8
from train import seqs
torch.set_num_threads(int(os.environ.get('NT', '1')))
ROOT = S.ROOT; OUT = f'{ROOT}/results_r31'; os.makedirs(OUT, exist_ok=True)
D8.CACHE = f'{OUT}/dec_scores'; os.makedirs(D8.CACHE, exist_ok=True)
C = 'sim_pfa_mix'; FR = 0.25; TAU = 0.65; DIRS = ('runs_r31/simdec',)
FAMS = {'probe': {'empty': 3, 'true_emb': 3, 'true_dp_emb': 3}, 'anchored': {'anc_empty': 5, 'anc_true_emb': 5, 'anc_true_dp_emb': 5}}
GATES = ('none', 'gstar', 'dp', 'roots', 'rand', 'easy', 'mid', 'oracle')


class _A:  # argument stub for R20.authored
    def __init__(s, cond): s.cond = cond; s.data = C


def hidden_states(users, n):
    """Replay the log generation of sim_pfa_mix; keep, for the first n test learners, the graded skills x after each
    decision position, their mastery (x >= 1), ability theta and speed."""
    W = R25.world(C); L = R25.learners(C, W, S.N_LOG, 4242)
    uid = {f'u{u:05d}': u for u in range(S.N_LOG)}; rows = [uid[u] for u in users[:n]]
    X = np.zeros((n, len(R13.DUMP_T), W['K'])); Q = np.zeros((S.N_LOG, S.T_LOG), int)
    for t in range(S.T_LOG):
        ch = L.walk_choice(); Q[:, t] = ch; L.step(ch, walk=True)
        if t in R13.DUMP_T: X[:, R13.DUMP_T.index(t)] = L.x[rows]
    return W, X, L.speed[rows], L.theta[rows], Q[rows]


def main():
    df = load(C, FR, 0); full = load(C, 1.0, 0); K = int(full.kc.max()) + 1
    q, r, users = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q)); qq = q.numpy(); rn = r.numpy()
    W, HX, SPD, TH, Qrep = hidden_states(users, n)
    names = R14.kc_names(full, K); perm = np.array([W['names'].index(nm) for nm in names])     # corpus KC -> world KC
    assert all((Qrep[i, :int((qq[i] < K).sum())] == perm[qq[i][qq[i] < K]]).all() for i in range(n)), 'replay mismatch'
    HX = HX[:, :, perm]; HM = HX >= 1.0; g, s_, l_ = W['g'][perm], W['s'][perm], W['l'][perm]
    Gs = R20.authored(_A('true_emb'), full, K).astype(np.float32); Gd = rewire(Gs, seed=1000)[0] > 0; Gb = Gs > 0
    roots = ~Gb.any(0)
    # judges fitted on the training learners
    tq, tr_, _ = seqs(full, K, 'train'); pa = PA.PAPFA(tq.numpy(), tr_.numpy(), K, Gs)
    P = dict(beta=np.asarray(pa.beta), gam=np.asarray(pa.gam), rho=np.asarray(pa.rho), w=np.asarray(pa.w), b0=float(pa.b0), eta=np.asarray(pa.eta), A=Gs)
    jp = f'{ROOT}/runs_r31/judge/{C}__f75__s0__empty__steps.pt'; sd_ = torch.load(jp); Kj = sd_['base.E.weight'].shape[0] - 1
    mj = FKGKT3(Kj, np.zeros((Kj, Kj), np.float32), recency=False); mj.load_state_dict(sd_); mj.eval()
    PJn, DJn = D8.scores(mj, torch.where(q >= K, torch.full_like(q, Kj), q), r, Kj, n, False); PJn, DJn = PJn[..., :K], DJn[..., :K]
    # decision models
    Msc = {}; AUC = {}
    for fam, conds in FAMS.items():
        for c, ns in conds.items():
            for rep in range(ns):
                Pm, Dm, tag, base = D8.model_scores(C, FR, c, rep, q, r, K, n, DIRS); Msc[(c, rep)] = (Pm, Dm); AUC[f'{c}|{rep}'] = D8.first_auc(base)
    ref = fit_reference(df, K); Msc[('reference', 0)] = D8.scores(ref, q, r, K, n, 'ref')
    tr = df[df.split == 'train']; first = tr.drop_duplicates(['user', 'kc'])
    kcrate = first.groupby('kc').correct.mean().reindex(range(K)).fillna(first.correct.mean()).values
    ok = np.ones((n, len(R13.DUMP_T)), bool)
    for v in list(Msc.values()) + [(PJn, DJn)]: ok &= ~np.isnan(v[0][..., 0])
    seen = np.zeros((n, len(R13.DUMP_T), K), bool)
    for i in range(n):
        for li, t in enumerate(R13.DUMP_T):
            h = qq[i, :t + 1]; seen[i, li, h[h < K]] = True
    pts = [(i, l) for i, l in zip(*np.nonzero(((~seen).sum(2) >= 2) & ok))]; grp = np.array([i for i, _ in pts])
    ug, gi = np.unique(grp, return_inverse=True); NG = len(ug); cnt = np.bincount(gi, minlength=NG); pts0 = pts
    # judge values at every point
    def passed_obs(i, l):
        h = qq[i, :R13.DUMP_T[l] + 1]; y = rn[i, :R13.DUMP_T[l] + 1]; last = {}
        for k_, y_ in zip(h, y):
            if k_ < K: last.setdefault(k_, []).append(y_)
        out = np.zeros(K, bool)
        for k_, ys in last.items(): out[k_] = len(ys) >= 2 and ys[-1] == 1 and ys[-2] == 1
        return out
    JV = {j: {} for j in ('true', 'true_succ', 'papfa_0', 'papfa_1', 'neural')}; PASS = {}; ORAC = {}
    sig = lambda z: 1 / (1 + np.exp(-z)); pt = lambda x, th: g + (1 - s_ - g) * sig(R25.SLOPE * (x - 0.5) + th)
    npre = Gb.sum(0)
    def fvec(x): return np.array([np.minimum(1.0, x[Gb[:, k]]).mean() if npre[k] else 1.0 for k in range(K)])
    def gain1(x, th, sp):                                                   # expected one-step rise of P_T on each KC
        f = fvec(x); p0 = pt(x, th); out = np.zeros(K)
        for y in (0, 1):
            d = l_ * sp * (R25.RHO + (1 - R25.RHO) * f) * (1 + 0.5 * y); out += np.where(y, p0, 1 - p0) * (pt(x + d, th) - p0)
        return out
    global TAU
    allp = []
    for i, l in pts0: allp += pt(HX[i, l], TH[i])[~seen[i, l]].tolist()
    TAU = float(np.median(allp))
    for i, l in pts:
        x = HX[i, l]; m = HM[i, l]; th = TH[i]; P0 = pt(x, th); G0 = gain1(x, th, SPD[i]); f0 = fvec(x)
        JV['true'][(i, l)] = (P0, G0)
        succ = np.zeros(K)
        for k in np.flatnonzero(~seen[i, l]):
            js = np.flatnonzero(Gb[k]);
            if not len(js): continue
            for y in (0, 1):
                x2 = x.copy(); x2[k] += l_[k] * SPD[i] * (R25.RHO + (1 - R25.RHO) * f0[k]) * (1 + 0.5 * y)
                succ[k] += (P0[k] if y else 1 - P0[k]) * (gain1(x2, th, SPD[i])[js] - G0[js]).sum()
        JV['true_succ'][(i, l)] = (P0, G0 + succ)
        st = state(np.where(qq[i] >= K, K, qq[i]), rn[i], R13.DUMP_T[l], K)
        for a in (0, 1):
            p_, V_, _ = judge(P, float(a), *st); JV[f'papfa_{a}'][(i, l)] = (p_, V_)
        JV['neural'][(i, l)] = (PJn[i, l], DJn[i, l])
        PASS[(i, l)] = passed_obs(i, l); ORAC[(i, l)] = ~((Gb & ~m[:, None]).any(0))
    out_tau = TAU
    share = {}
    for j in JV:
        for comp, name in ((1, 'V'), (0, 'P')):
            vv = []; vk = []
            for i, l in pts:
                idx = np.flatnonzero(~seen[i, l]); vv += JV[j][(i, l)][comp][idx].tolist(); vk += idx.tolist()
            vv = np.array(vv); vk = np.array(vk); km = np.bincount(vk, weights=vv, minlength=K) / np.maximum(np.bincount(vk, minlength=K), 1)
            share[f'{j}|{name}'] = float(1 - ((vv - km[vk]) ** 2).sum() / ((vv - vv.mean()) ** 2).sum())
    # gates
    rng = np.random.default_rng(7); G = {}
    for i, l in pts:
        idx = np.flatnonzero(~seen[i, l]); ps = PASS[(i, l)]
        og = ~((Gb[:, idx] & ~ps[:, None]).any(0)); od = ~((Gd[:, idx] & ~ps[:, None]).any(0)); m_ = int(og.sum()) if og.any() else len(idx)
        oo = ORAC[(i, l)][idx]
        G[(i, l)] = dict(none=[idx], gstar=[idx[og] if og.any() else idx], dp=[idx[od] if od.any() else idx], roots=[idx[roots[idx]] if roots[idx].any() else idx],
                         rand=[rng.choice(idx, m_, replace=False) for _ in range(5)], easy=[idx[np.argsort(-kcrate[idx], kind='stable')[:m_]]],
                         mid=[idx[np.argsort(np.abs(kcrate[idx] - TAU), kind='stable')[:m_]]], oracle=[idx[oo] if oo.any() else idx])
    out = dict(tau=out_tau, points=len(pts), learners=NG, auc_first=AUC, kc_identity_share=share, judges={})
    for jn in JV:
        R = {}
        for rule in ('gain', 'target'):
            def loss(i, l, k):
                Pj, Vj = JV[jn][(i, l)]; idx = G[(i, l)]['none'][0]
                return np.abs(Pj[k] - TAU) - np.abs(Pj[idx] - TAU).min() if rule == 'target' else Vj[idx].max() - Vj[k]
            pick = lambda Pm, Dm, i, l, cand: cand[np.argmin(np.abs(Pm[i, l, cand] - TAU))] if rule == 'target' else cand[np.argmax(Dm[i, l, cand])]
            Q = {}
            for key, (Pm, Dm) in Msc.items():
                gl = GATES if key[0] in ('empty', 'anc_empty', 'reference') else ('none', 'gstar', 'dp')
                for gt in gl:
                    Q[(key, gt)] = np.array([np.mean([loss(i, l, pick(Pm, Dm, i, l, cand)) for cand in G[(i, l)][gt]]) for i, l in pts])
            anchors = dict(random=float(np.mean([np.mean([loss(i, l, k) for k in G[(i, l)]['none'][0]]) for i, l in pts])),
                           kc_rate_rule=float(np.mean([loss(i, l, G[(i, l)]['none'][0][np.argmin(np.abs(kcrate[G[(i, l)]['none'][0]] - TAU))]) for i, l in pts])),
                           easiest=float(np.mean([loss(i, l, G[(i, l)]['none'][0][np.argmax(kcrate[G[(i, l)]['none'][0]])]) for i, l in pts])),
                           largest_gamma=float(np.mean([loss(i, l, G[(i, l)]['none'][0][np.argmax(P['gam'][G[(i, l)]['none'][0]])]) for i, l in pts])))
            GS = {k_: np.bincount(gi, weights=v, minlength=NG) for k_, v in Q.items()}
            res = dict(anchors=anchors, policy_means={f'{k[0][0]}|{k[0][1]}|{k[1]}': float(v.mean()) for k, v in Q.items()}, families={})
            for fam, conds in FAMS.items():
                cl = list(conds); ctrl, gst, gdp = cl
                means = {f'{c}|{gt}|{rep}': float(Q[((c, rep), gt)].mean()) for c, ns in conds.items() for rep in range(ns) for gt in (GATES if c == ctrl else ('none', 'gstar', 'dp'))}
                dfree = sum(ns - 1 for ns in conds.values())
                ss = sum(np.var([means[f'{c}|none|{rep}'] for rep in range(ns)], ddof=1) * (ns - 1) for c, ns in conds.items()); sd = float(np.sqrt(ss / dfree))
                base_loss = float(np.mean([means[f'{ctrl}|none|{rep}'] for rep in range(conds[ctrl])]))
                comps = {'input G* - empty': ((gst, 'none'), (ctrl, 'none')), 'input G* - DP(G*)': ((gst, 'none'), (gdp, 'none')),
                         'gate G* - none (control)': ((ctrl, 'gstar'), (ctrl, 'none')), 'gate G* - DP(G*) (control)': ((ctrl, 'gstar'), (ctrl, 'dp')),
                         'gate G* - roots (control)': ((ctrl, 'gstar'), (ctrl, 'roots')), 'gate G* - random (control)': ((ctrl, 'gstar'), (ctrl, 'rand')),
                         'gate G* - easy (control)': ((ctrl, 'gstar'), (ctrl, 'easy')), 'gate oracle - none (control)': ((ctrl, 'oracle'), (ctrl, 'none')),
                         'input G* + gate G* - control': ((gst, 'gstar'), (ctrl, 'none'))}
                rb = np.random.default_rng(0); boot = {k_: [] for k_ in comps}; bsd = {k_: [] for k_ in comps}
                for _ in range(2000):
                    ii = rb.integers(0, NG, NG); cc = cnt[ii].sum(); s__ = sd * np.sqrt(dfree / rb.chisquare(dfree))
                    for k_, (a_, b_) in comps.items():
                        sa = rb.integers(0, conds[a_[0]], conds[a_[0]]); sb = rb.integers(0, conds[b_[0]], conds[b_[0]])
                        e = np.mean([GS[((a_[0], x), a_[1])][ii].sum() / cc for x in sa]) - np.mean([GS[((b_[0], x), b_[1])][ii].sum() / cc for x in sb])
                        boot[k_].append(e); bsd[k_].append(e / s__)
                E = {}
                for k_, (a_, b_) in comps.items():
                    m_ = np.mean([means[f'{a_[0]}|{a_[1]}|{x}'] for x in range(conds[a_[0]])]) - np.mean([means[f'{b_[0]}|{b_[1]}|{x}'] for x in range(conds[b_[0]])])
                    lo, hi = np.quantile(boot[k_], [0.025, 0.975]); slo, shi = np.quantile(bsd[k_], [0.025, 0.975])
                    E[k_] = dict(mean=float(m_), lo=float(lo), hi=float(hi), relative=float(m_ / base_loss), in_seed_sd=float(m_ / sd), sd_lo=float(slo), sd_hi=float(shi))
                res['families'][fam] = dict(means=means, seed_sd=sd, seed_sd_ci=[float(sd * np.sqrt(dfree / chi2.ppf(0.975, dfree))), float(sd * np.sqrt(dfree / chi2.ppf(0.025, dfree)))],
                                            seed_df=dfree, control_loss=base_loss, effects=E)
            R[rule] = res
        out['judges'][jn] = R
    for jn, tn in (('papfa_0', 'true'), ('papfa_1', 'true'), ('neural', 'true'), ('papfa_0', 'true_succ'), ('papfa_1', 'true_succ'), ('neural', 'true_succ')):
        for rule in ('gain', 'target'):
            if tn == 'true_succ' and rule == 'target': continue
            a = out['judges'][jn][rule]['policy_means']; b = out['judges'][tn][rule]['policy_means']; ks = sorted(a)
            aa = [a[k] for k in ks] + [out['judges'][jn][rule]['anchors'][x] for x in ('random', 'kc_rate_rule', 'easiest', 'largest_gamma')]
            bb = [b[k] for k in ks] + [out['judges'][tn][rule]['anchors'][x] for x in ('random', 'kc_rate_rule', 'easiest', 'largest_gamma')]
            rho = spearmanr(aa, bb); out.setdefault('rank_agreement_with_truth', {})[f'{jn}|{tn}|{rule}'] = dict(spearman=float(rho.statistic), p=float(rho.pvalue), n=len(aa))
    json.dump(out, open(f'{OUT}/simdec_pfa.json', 'w'), indent=1)
    for jn in JV:
        for rule in ('gain', 'target'):
            R = out['judges'][jn][rule]; print(jn, rule, {k: round(v, 4) for k, v in R['anchors'].items()})
            for fam, F in R['families'].items():
                print('  ', fam, 'ctrl', round(F['control_loss'], 4), 'sd', round(F['seed_sd'], 4))
                for k_, e in F['effects'].items(): print('     ', k_, round(e['mean'], 4), round(e['lo'], 4), round(e['hi'], 4), f"{100 * e['relative']:+.0f}%", round(e['in_seed_sd'], 1), round(e['sd_lo'], 1), round(e['sd_hi'], 1))
    print(json.dumps(out['rank_agreement_with_truth'], indent=0)); print(share)


if __name__ == '__main__':
    main()
