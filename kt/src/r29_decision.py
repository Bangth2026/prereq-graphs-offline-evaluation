"""Release 15.0.0: the Junyi decision ladder, third pass (reviewer report on V3, N2, N3, N5, minor 8).

Extends r28_decision.py:
  * Anchored decision models with TEN seeds for the empty graph, the map and its rewiring (three for G and DP(G)), and a
    diagnosis of the seed regimes (N2): per anchored model, the mean absolute residual logit relative to the reference's
    logit at the candidates, the share of decision points at which its gain-rule choice equals the reference's, its
    first-attempt AUC and its shortfall; effects conditional on regime.
  * A NEURAL judge (N3.3): the empty-graph probe trained on the 75% of training learners disjoint from the decision models
    (r29_judge_train.py). Its P_J is the predicted success and its V_J(k) the expected one-step increase of the success
    on k itself after practising k (exact rollout); no structure between KCs.
  * Non-personalised policies (N3.1, N3 last paragraph): gain rule by highest training proportion correct ("easiest") and by
    largest fitted KC practice slope gamma_k of PA-PFA; the KC-rate target rule alone and restricted to the roots gate.
  * Share of the variance of V_J over (learner, candidate KC) pairs explained by KC fixed effects (N3.2).
  * Seed SD (N5): its 95% interval from the chi-square distribution with sum(n_seeds - 1) degrees of freedom, and the
    intervals in seed SDs computed with an independent chi-square draw of the seed SD in every bootstrap replicate
    (learners and seeds resampled for the effect).
Output: results_r29/decision_junyi_r29.json
"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load, rewire, FKGKT3
import r13_controls as R13
from r26_papfa_dec import state, judge
import r28_decision as D8
from train import seqs
from scipy.stats import chi2
torch.set_num_threads(int(os.environ.get('NT', '1')))
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r29'; os.makedirs(OUT, exist_ok=True)
D8.CACHE = f'{ROOT}/results_r28/dec_scores'; TAU = 0.65; SG = D8.SG; LG = D8.LG
DIRS = ('runs_r29/dec_anc', 'runs_r28/dec_anc', 'runs_r27/dec', 'runs_r26/dec', 'runs_r24/dec')
FAMS = {'probe': {c: 3 for c in ('empty', 'support_emb', 'dp_emb', 'map_emb', 'map_dp_emb')},
        'anchored': {'anc_empty': 10, 'anc_support_emb': 3, 'anc_dp_emb': 3, 'anc_map_emb': 10, 'anc_map_dp_emb': 10}}
if os.environ.get('R29_TEST'): FAMS['anchored'] = {c: 3 for c in FAMS['anchored']}; OUT = OUT + '/test'; os.makedirs(OUT, exist_ok=True)
GATES = {'probe': ('none', 'map', 'dp', 'rand', 'easy', 'roots', 'mid'), 'anchored': ('none', 'map', 'easy', 'roots')}


def main():
    Pz = np.load(f'{ROOT}/results_r26/papfa_map.npz'); P = {k: Pz[k] for k in Pz.files}; P['b0'] = float(P['b0'])
    Ks = len(P['beta']); df = load('junyi', 0.25, 0); K = int(df.kc.max()) + 1
    q, r, _ = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q)); qn = np.where(q.numpy() >= K, Ks, q.numpy()); rn = r.numpy()
    M = {}; AUC = {}
    for fam, conds in FAMS.items():
        for c, ns in conds.items():
            for rep in range(ns):
                Pm, Dm, tag, base = D8.model_scores('junyi', 0.25, c, rep, q, r, K, n, DIRS); M[(c, rep)] = (Pm, Dm); AUC[(c, rep)] = D8.first_auc(base)
    z = np.load(f'{D8.CACHE}/junyi__f25__s0__pfa_reference.npz'); M[('reference', 0)] = (z['P'], z['D'])
    jp = f'{ROOT}/runs_r29/judge/junyi__f75__s0__empty__steps'; cp = f'{OUT}/judge_scores.npz'
    if os.path.exists(cp): z = np.load(cp); PJn, DJn = z['P'], z['D']
    else:
        sd_ = torch.load(f'{jp}.pt'); Kj = sd_['base.E.weight'].shape[0] - 1
        m = FKGKT3(Kj, np.zeros((Kj, Kj), np.float32), recency=False); m.load_state_dict(sd_); m.eval()
        qj = torch.where(q >= K, torch.full_like(q, Kj), q)
        PJn, DJn = D8.scores(m, qj, r, Kj, n, False); PJn, DJn = PJn[..., :K], DJn[..., :K]; np.savez_compressed(cp, P=PJn, D=DJn)
    seen = np.zeros((n, len(R13.DUMP_T), K), bool); qq = q.numpy()
    for i in range(n):
        for l, t in enumerate(R13.DUMP_T):
            h = qq[i, :t + 1]; seen[i, l, h[h < K]] = True
    tr = df[df.split == 'train']; kcrate = tr.groupby('kc').correct.mean().reindex(range(K)).fillna(tr.correct.mean()).values
    gam = P['gam'][:K]
    ok = np.ones(seen.shape[:2], bool)
    for key in M: ok &= ~np.isnan(M[key][0][..., 0])
    ok &= ~np.isnan(PJn[..., 0])
    A = (P['A'] > 0)[:K, :K]; Adp = rewire(P['A'].astype(np.float32), seed=1000)[0][:K, :K] > 0; roots = ~A.any(0)
    pts = [(i, l) for i, l in zip(*np.nonzero(((~seen).sum(2) >= 2) & ok))]; grp = np.array([i for i, _ in pts])
    ug, gi = np.unique(grp, return_inverse=True); NG = len(ug); cnt = np.bincount(gi, minlength=NG)
    out = dict(points=len(pts), learners=NG, auc_first={f'{c}|{rep}': v for (c, rep), v in AUC.items()})
    # regime diagnostics of the anchored models (gain rule choices against the reference's)
    Pref, Dref = M[('reference', 0)]; diag = {}
    for c, ns in FAMS['anchored'].items():
        for rep in range(ns):
            Pa, Da = M[(c, rep)]; res = []; agree = []
            for i, l in pts:
                idx = np.flatnonzero(~seen[i, l]); pa = np.clip(Pa[i, l, idx], 1e-6, 1 - 1e-6); pr = np.clip(Pref[i, l, idx], 1e-6, 1 - 1e-6)
                res.append(np.mean(np.abs(LG(pa) - LG(pr))) / np.mean(np.abs(LG(pr)))); agree.append(idx[np.argmax(Da[i, l, idx])] == idx[np.argmax(Dref[i, l, idx])])
            diag[f'{c}|{rep}'] = dict(residual_ratio=float(np.mean(res)), agree_with_reference=float(np.mean(agree)), auc_first=AUC[(c, rep)])
    judges = {'papfa_0': 0.0, 'papfa_1': 1.0, 'papfa_6': 6.0, 'neural': None}
    for jn, alpha in judges.items():
        J = {}; vv = []; vk = []
        for i, l in pts:
            idx = np.flatnonzero(~seen[i, l])
            if alpha is None:
                p = PJn[i, l]; V = DJn[i, l]; passed = None
            else:
                s, f, last, att = state(qn[i], rn[i], R13.DUMP_T[l], Ks); p, V, passed = judge(P, alpha, s, f, last, att); p, V, passed = p[:K], V[:K], passed[:K]
            if passed is None:
                h = qq[i, :R13.DUMP_T[l] + 1]; y = rn[i, :R13.DUMP_T[l] + 1]; passed = np.zeros(K, bool); last = {}
                for k_, y_ in zip(h, y):
                    if k_ < K: last.setdefault(k_, []).append(y_)
                for k_, ys in last.items(): passed[k_] = len(ys) >= 2 and ys[-1] == 1 and ys[-2] == 1
            J[(i, l)] = (p, V, passed); vv += V[idx].tolist(); vk += idx.tolist()
        vv = np.array(vv); vk = np.array(vk); km = np.bincount(vk, weights=vv, minlength=K) / np.maximum(np.bincount(vk, minlength=K), 1)
        R = dict(V_share_explained_by_KC=float(1 - ((vv - km[vk]) ** 2).sum() / ((vv - vv.mean()) ** 2).sum()))
        rng = np.random.default_rng(7); G = {}
        for i, l in pts:
            idx = np.flatnonzero(~seen[i, l]); passed = J[(i, l)][2]
            om = ~((A[:, idx] & ~passed[:, None]).any(0)); od = ~((Adp[:, idx] & ~passed[:, None]).any(0)); m_ = int(om.sum()) if om.any() else len(idx)
            G[(i, l)] = dict(none=[idx], map=[idx[om] if om.any() else idx], dp=[idx[od] if od.any() else idx], rand=[rng.choice(idx, m_, replace=False) for _ in range(5)],
                             easy=[idx[np.argsort(-kcrate[idx], kind='stable')[:m_]]], roots=[idx[roots[idx]] if roots[idx].any() else idx],
                             mid=[idx[np.argsort(np.abs(kcrate[idx] - TAU), kind='stable')[:m_]]])
        for rule in ('gain', 'target'):
            def loss(i, l, k):
                ps, V, _ = J[(i, l)]; idx = G[(i, l)]['none'][0]
                return np.abs(ps[k] - TAU) - np.abs(ps[idx] - TAU).min() if rule == 'target' else V[idx].max() - V[k]
            Q = {}
            for fam, conds in FAMS.items():
                for c, ns in conds.items():
                    for rep in range(ns):
                        Ptr, Dtr = M[(c, rep)]
                        for g in GATES[fam]:
                            Q[((c, rep), g)] = np.array([np.mean([loss(i, l, cand[np.argmin(np.abs(Ptr[i, l, cand] - TAU))] if rule == 'target' else cand[np.argmax(Dtr[i, l, cand])]) for cand in G[(i, l)][g]]) for i, l in pts])
            Ptr, Dtr = M[('reference', 0)]
            for g in ('none', 'easy', 'roots', 'map'):
                Q[(('reference', 0), g)] = np.array([loss(i, l, (lambda cand: cand[np.argmin(np.abs(Ptr[i, l, cand] - TAU))] if rule == 'target' else cand[np.argmax(Dtr[i, l, cand])])(G[(i, l)][g][0])) for i, l in pts])
            anchors = dict(random=float(np.mean([np.mean([loss(i, l, k) for k in G[(i, l)]['none'][0]]) for i, l in pts])),
                           kc_rate_rule=float(np.mean([loss(i, l, G[(i, l)]['none'][0][np.argmin(np.abs(kcrate[G[(i, l)]['none'][0]] - TAU))]) for i, l in pts])),
                           kc_rate_rule_in_roots_gate=float(np.mean([loss(i, l, G[(i, l)]['roots'][0][np.argmin(np.abs(kcrate[G[(i, l)]['roots'][0]] - TAU))]) for i, l in pts])),
                           easiest=float(np.mean([loss(i, l, G[(i, l)]['none'][0][np.argmax(kcrate[G[(i, l)]['none'][0]])]) for i, l in pts])),
                           largest_gamma=float(np.mean([loss(i, l, G[(i, l)]['none'][0][np.argmax(gam[G[(i, l)]['none'][0]])]) for i, l in pts])),
                           reference={g: float(Q[(('reference', 0), g)].mean()) for g in ('none', 'easy', 'roots', 'map')}, oracle=0.0)
            GS = {k_: np.bincount(gi, weights=v, minlength=NG) for k_, v in Q.items()}
            res = dict(anchors=anchors, families={})
            for fam, conds in FAMS.items():
                cl = list(conds); ctrl = cl[0]; gm = cl[3]
                means = {f'{c}|{g}|{rep}': float(Q[((c, rep), g)].mean()) for c, ns in conds.items() for g in GATES[fam] for rep in range(ns)}
                dfree = sum(ns - 1 for ns in conds.values())
                ss = sum(np.var([means[f'{c}|none|{rep}'] for rep in range(ns)], ddof=1) * (ns - 1) for c, ns in conds.items()); sd = float(np.sqrt(ss / dfree))
                sd_ci = [float(sd * np.sqrt(dfree / chi2.ppf(0.975, dfree))), float(sd * np.sqrt(dfree / chi2.ppf(0.025, dfree)))]
                base_loss = float(np.mean([means[f'{ctrl}|none|{rep}'] for rep in range(conds[ctrl])]))
                comps = {f'input {c} - {ctrl}': ((c, 'none'), (ctrl, 'none')) for c in cl[1:]}
                comps[f'edges {cl[1]} - {cl[2]}'] = ((cl[1], 'none'), (cl[2], 'none')); comps[f'edges {cl[3]} - {cl[4]}'] = ((cl[3], 'none'), (cl[4], 'none'))
                for g in GATES[fam][1:]: comps[f'gate {g} - none (control)'] = ((ctrl, g), (ctrl, 'none'))
                if 'roots' in GATES[fam]: comps['gate map - roots (control)'] = ((ctrl, 'map'), (ctrl, 'roots'))
                comps['input map + easy gate - control + easy gate'] = ((gm, 'easy'), (ctrl, 'easy'))
                rb = np.random.default_rng(0); E = {}
                boot = {k_: [] for k_ in comps}; bsd = {k_: [] for k_ in comps}
                for _ in range(2000):
                    ii = rb.integers(0, NG, NG); cc = cnt[ii].sum(); s_ = sd * np.sqrt(dfree / rb.chisquare(dfree))
                    for k_, (a_, b_) in comps.items():
                        sa = rb.integers(0, conds[a_[0]], conds[a_[0]]); sb = rb.integers(0, conds[b_[0]], conds[b_[0]])
                        e = np.mean([GS[((a_[0], s), a_[1])][ii].sum() / cc for s in sa]) - np.mean([GS[((b_[0], s), b_[1])][ii].sum() / cc for s in sb])
                        boot[k_].append(e); bsd[k_].append(e / s_)
                for k_, (a_, b_) in comps.items():
                    m_ = np.mean([means[f'{a_[0]}|{a_[1]}|{s}'] for s in range(conds[a_[0]])]) - np.mean([means[f'{b_[0]}|{b_[1]}|{s}'] for s in range(conds[b_[0]])])
                    lo, hi = np.quantile(boot[k_], [0.025, 0.975]); slo, shi = np.quantile(bsd[k_], [0.025, 0.975])
                    E[k_] = dict(mean=float(m_), lo=float(lo), hi=float(hi), relative=float(m_ / base_loss), in_seed_sd=float(m_ / sd), sd_lo=float(slo), sd_hi=float(shi))
                x = np.array([AUC[(c, rep)] for c, ns in conds.items() for rep in range(ns)]); y = np.array([means[f'{c}|none|{rep}'] for c, ns in conds.items() for rep in range(ns)])
                xm = np.array([np.mean([AUC[(c, rep)] for rep in range(ns)]) for c, ns in conds.items()]); ym = np.array([np.mean([means[f'{c}|none|{rep}'] for rep in range(ns)]) for c, ns in conds.items()])
                res['families'][fam] = dict(means=means, seed_sd=sd, seed_sd_ci=sd_ci, seed_df=dfree, control_loss=base_loss, effects=E,
                                            slope_models=float(np.polyfit(x, y, 1)[0]), slope_inputs=float(np.polyfit(xm, ym, 1)[0]))
                if fam == 'anchored':                                       # regimes: low / high shortfall seeds
                    thr = float(np.median(y)); lowset = {(c, rep) for c, ns in conds.items() for rep in range(ns) if means[f'{c}|none|{rep}'] < thr}
                    res['families'][fam]['regime_threshold'] = thr
                    res['families'][fam]['regime_counts'] = {c: int(sum((c, rep) in lowset for rep in range(ns))) for c, ns in conds.items()}
                    cond_eff = {}
                    for reg, sel in (('low', True), ('high', False)):
                        def mm(c, g='none'): v = [means[f'{c}|{g}|{rep}'] for rep in range(conds[c]) if ((c, rep) in lowset) == sel]; return (float(np.mean(v)) if v else None, len(v))
                        cond_eff[reg] = {c: mm(c) for c in conds}
                    res['families'][fam]['by_regime'] = cond_eff
            R[rule] = res
        out[jn] = R
        print(jn, json.dumps({rule: {'anchors': R[rule]['anchors'], **{fam: {k_: (round(v['mean'], 4), round(v['lo'], 4), round(v['hi'], 4), round(100 * v['relative']), round(v['in_seed_sd'], 1), round(v['sd_lo'], 1), round(v['sd_hi'], 1)) for k_, v in F['effects'].items()} for fam, F in R[rule]['families'].items()}} for rule in ('gain', 'target')})[:5000], R['V_share_explained_by_KC'], flush=True)
        out['anchored_diagnostics'] = diag
        json.dump(out, open(f'{OUT}/decision_junyi_r29.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
