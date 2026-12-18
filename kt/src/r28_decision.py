"""Release 14.0.0: the decision ladder, extended (reviewer report on V2, M1, M2, M3, M4, M6, M7, minor 7).

Generalises r27_decision.py to any corpus with an authored graph and adds:
  * ANCHORED decision models (M1): the anchored probe (r27_controls.Anchored) with the five inputs and three seeds at 25%;
    its predicted success and one-step gain add the fixed PFA reference's logit before and after the hypothetical
    attempt (exact one-step rollout of the probe, r23_gain, plus the reference's counts updated by the attempt).
  * The PFA REFERENCE ALONE as a decision model (M1).
  * Gates (M2): none; passed gate on the graph; passed gate on DP(graph); random and easy gates of the same size as the
    graph gate; a ROOTS gate (exactly the candidates without prerequisites in the graph); a DIFFICULTY-MATCHED gate (the
    candidates whose training proportion correct is closest to tau = 0.65, same size as the graph gate). Share of the graph
    gate's open candidates that are roots.
  * Descriptives of roots vs non-roots (M2.3): judge-predicted success, its distance to tau, and the control's calibration.
  * Anchors in absolute units (M4a): mean shortfall/regret of random choice, of the KC-rate rule and of the best policy
    (the learning oracle has shortfall 0 by definition); effects in absolute units, relative to the control's mean loss
    and in seed SDs with the seed SD re-estimated in every bootstrap replicate (M4b).
  * AUC translation with intervals (M6): slope of mean quality on first-attempt AUC over the 15 models and over the five
    input means, with learner-bootstrap intervals for the slope and for delta_dec; the noise-injection slope with a
    learner-bootstrap interval of the regret part.
  * Decision points per position and effects by position (minor 7).
Usage: python r28_decision.py junyi | dbe_kt22
Output: results_r28/decision_<corpus>.json; candidate scores cached in results_r28/dec_scores/
"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load, rewire, FKGKT3
import r13_controls as R13, r24_gain_real as GR
from r26_papfa_dec import state, judge
from r27_controls import Anchored
import r27_cmpc as C27
from train import seqs
from sklearn.metrics import roc_auc_score
torch.set_num_threads(int(os.environ.get('NT', '1')))
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r28'; CACHE = f'{OUT}/dec_scores'
os.makedirs(CACHE, exist_ok=True); TAU = 0.65; SG = lambda z: 1 / (1 + np.exp(-z)); LG = lambda p: np.log(p / (1 - p))
GATES = ('none', 'map', 'dp', 'rand', 'easy', 'roots', 'mid')


def cfg(corpus):
    if corpus == 'junyi':
        Pz = np.load(f'{ROOT}/results_r26/papfa_map.npz'); P = {k: Pz[k] for k in Pz.files}; P['b0'] = float(P['b0'])
        conds = ('empty', 'support_emb', 'dp_emb', 'map_emb', 'map_dp_emb')
        fams = {'probe': conds, 'anchored': tuple('anc_' + c for c in conds)}
        return P, 0.25, fams, ('runs_r28/dec_anc', 'runs_r27/dec', 'runs_r26/dec', 'runs_r24/dec')
    P, _, _ = C27.parameters('dbe_kt22'); P['b0'] = float(P['b0'])
    return P, 0.5, {'probe': ('empty', 'expert_emb', 'expert_dp_emb')}, ('runs_r28/dec_dbe',)


def path_of(corpus, frac, cond, rep, dirs):
    tag = f'{corpus}__f{int(frac * 100)}__s0__{cond}' + (f'__rep{rep}' if rep else '') + '__steps'
    for d in dirs:
        if os.path.exists(f'{ROOT}/{d}/{tag}.pt'): return f'{ROOT}/{d}/{tag}', tag
    raise FileNotFoundError(tag)


def rollout(m, q, r):
    """As r23_gain.gain_scores, returning the probe's P and its predictions after an attempt with outcome 0 and 1."""
    b = m.base; K = m.K
    with torch.no_grad():
        q = torch.as_tensor(q).clamp(max=K); r = torch.as_tensor(r); B, T = q.shape
        Z = b.kc_repr(); x = Z[q] + b.R(r); h, hn = b.rnn(x); zn = Z[:K]; d = zn.size(1); kk = torch.arange(K).view(1, K, 1)
        lg = torch.einsum('kd,btd->bkt', m.Wq(zn), m.Wk(x)) / m.d ** 0.5 + m.bsame * (kk == q.unsqueeze(1)).float()
        lg = lg + m.bpre * m.S[q.unsqueeze(1).expand(-1, K, -1), kk.expand(B, -1, T)] + m.bsuc * m.S[kk.expand(B, -1, T), q.unsqueeze(1).expand(-1, K, -1)]
        V = m.Wv(x); hl = h[:, -1]; hh = hl.unsqueeze(1).expand(-1, K, -1); z = zn.unsqueeze(0).expand(B, -1, -1)
        a0 = torch.softmax(lg, -1); P = torch.sigmoid(m.out(torch.cat([hh, torch.einsum('bkt,btd->bkd', a0, V), z, hh * z], 2)).squeeze(2))
        Sd = torch.diagonal(m.S[:K, :K]); outs = []
        for y in (0, 1):
            xn = zn + b.R(torch.full((K,), y, dtype=torch.long))
            h1, _ = b.rnn(xn.unsqueeze(0).expand(B, -1, -1).reshape(B * K, 1, d), hn.repeat_interleave(K, dim=1)); h1 = h1.reshape(B, K, d)
            ln = (m.Wq(zn) * m.Wk(xn)).sum(1) / m.d ** 0.5 + m.bsame + (m.bpre + m.bsuc) * Sd
            a = torch.softmax(torch.cat([lg, ln.view(1, K, 1).expand(B, -1, -1)], 2), -1)
            c = torch.einsum('bkt,btd->bkd', a[:, :, :T], V) + a[:, :, T:] * m.Wv(xn).unsqueeze(0)
            outs.append(torch.sigmoid(m.out(torch.cat([h1, c, z, h1 * z], 2)).squeeze(2)))
    return P.numpy().astype(float), outs[0].numpy().astype(float), outs[1].numpy().astype(float)


def ref_logits(ref, q, r, K):
    """Reference logit for every KC now and after an attempt with outcome 0 / 1: [B, K] x 3."""
    B = q.shape[0]; out = []
    s = np.zeros((B, K)); f = np.zeros((B, K)); S = np.zeros(B); F = np.zeros(B)
    for i in range(B):
        for k, y in zip(q[i], r[i]):
            if k >= K: break
            s[i, k] += y; f[i, k] += 1 - y; S[i] += y; F[i] += 1 - y
    g = lambda s_, f_, S_, F_: (ref['b0'] + ref['beta'][None, :K] + ref['gam'][None, :K] * np.log1p(s_) + ref['rho'][None, :K] * np.log1p(f_)
                                + ref['w'][0] * np.log1p(S_)[:, None] + ref['w'][1] * np.log1p(F_)[:, None] + ref['w'][2] * ((S_ + 1) / (S_ + F_ + 2))[:, None])
    return g(s, f, S, F), g(s, f + 1, S, F + 1), g(s + 1, f, S + 1, F)


def scores(m, q, r, K, n, anchored):
    L = len(R13.DUMP_T); P = np.full((n, L, K), np.nan); D = np.full((n, L, K), np.nan)
    for li, t in enumerate(R13.DUMP_T):
        if t + 1 >= q.shape[1]: continue
        idx = np.flatnonzero((q[:n, t + 1] < K).numpy())
        for i0 in range(0, len(idx), 16):
            b = idx[i0:i0 + 16]; qq = q[b, :t + 1].numpy(); rr = r[b, :t + 1].numpy()
            if anchored == 'ref':
                o, o0, o1 = ref_logits(m, qq, rr, K); p = SG(o); P[b, li] = p; D[b, li] = p * SG(o1) + (1 - p) * SG(o0) - p; continue
            base = m.base if anchored else m
            p, p0, p1 = rollout(base, qq, rr)
            if anchored:
                o, o0, o1 = ref_logits({k: v.numpy() if torch.is_tensor(v) else v for k, v in dict(b0=float(m.b0), beta=m.beta, gam=m.gam, rho=m.rho, w=m.w).items()}, qq, rr, K)
                p = SG(LG(np.clip(p, 1e-6, 1 - 1e-6)) + o); p0 = SG(LG(np.clip(p0, 1e-6, 1 - 1e-6)) + o0); p1 = SG(LG(np.clip(p1, 1e-6, 1 - 1e-6)) + o1)
            P[b, li] = p[:, :K]; D[b, li] = (p * p1 + (1 - p) * p0 - p)[:, :K]
    return P, D


def model_scores(corpus, frac, cond, rep, q, r, K, n, dirs):
    base, tag = path_of(corpus, frac, cond, rep, dirs); cp = f'{CACHE}/{tag}.npz'
    if os.path.exists(cp): z = np.load(cp); return z['P'], z['D'], tag, base
    m0 = FKGKT3(K, np.zeros((K, K), np.float32), recency=False)
    if cond.startswith('anc_'):
        z = {k: np.zeros(K) for k in ('beta', 'gam', 'rho')}; z['w'] = np.zeros(3); z['b0'] = 0.0
        m = Anchored(m0, z, K); m.load_state_dict(torch.load(f'{base}.pt')); m.eval(); P, D = scores(m, q, r, K, n, True)
    else:
        m0.load_state_dict(torch.load(f'{base}.pt')); m0.eval(); P, D = scores(m0, q, r, K, n, False)
    np.savez_compressed(cp, P=P, D=D); return P, D, tag, base


def first_auc(base, noise=0.0, seed=0):
    z = np.load(f'{base}_pred.npz'); m = z['new'].astype(bool); p = z['p'][m].astype(float); y = z['y'][m]
    if noise > 0: p = SG(LG(np.clip(p, 1e-6, 1 - 1e-6)) + np.random.default_rng(seed).normal(0, noise, len(p)))
    return float(roc_auc_score(y, p))


def main(corpus):
    P, frac, fams, dirs = cfg(corpus); Ks = len(P['beta']); df = load(corpus, frac, 0); K = int(df.kc.max()) + 1
    q, r, _ = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q)); qn = np.where(q.numpy() >= K, Ks, q.numpy()); rn = r.numpy()
    M = {}; AUC = {}; BASE = {}
    for fam, conds in fams.items():
        for c in conds:
            for rep in range(3):
                Pm, Dm, tag, base = model_scores(corpus, frac, c, rep, q, r, K, n, dirs); M[(c, rep)] = (Pm, Dm); AUC[(c, rep)] = first_auc(base); BASE[(c, rep)] = base
                print('scores', tag, round(AUC[(c, rep)], 4), flush=True)
    if corpus == 'junyi':                                             # the PFA reference alone, fitted on the 25% training learners
        from r27_controls import fit_reference
        cp = f'{CACHE}/{corpus}__f25__s0__pfa_reference.npz'
        if os.path.exists(cp): z = np.load(cp); M[('reference', 0)] = (z['P'], z['D'])
        else:
            ref = fit_reference(df, K); Pm, Dm = scores(ref, q, r, K, n, 'ref'); np.savez_compressed(cp, P=Pm, D=Dm); M[('reference', 0)] = (Pm, Dm)
    seen = np.zeros((n, len(R13.DUMP_T), K), bool); qq = q.numpy()
    for i in range(n):
        for l, t in enumerate(R13.DUMP_T):
            h = qq[i, :t + 1]; seen[i, l, h[h < K]] = True
    tr = df[df.split == 'train']; kcrate = tr.groupby('kc').correct.mean().reindex(range(K)).fillna(tr.correct.mean()).values
    ok = np.ones(seen.shape[:2], bool)
    for key in M: ok &= ~np.isnan(M[key][0][..., 0])
    A = (P['A'] > 0)[:K, :K]; Adp = rewire(P['A'].astype(np.float32), seed=1000)[0][:K, :K] > 0; roots = ~A.any(0)
    probe_conds = fams['probe']; out = dict(K=K, auc_first={f'{c}|{rep}': v for (c, rep), v in AUC.items()}, fams={k: list(v) for k, v in fams.items()},
                                           roots=int(roots.sum()), roots_share=float(roots.mean()))
    pts = [(i, l) for i, l in zip(*np.nonzero(((~seen).sum(2) >= 2) & ok))]; grp = np.array([i for i, _ in pts]); pos = np.array([l for _, l in pts])
    out['points'] = len(pts); out['learners'] = int(len(set(grp.tolist())))
    out['points_by_position'] = {str(R13.DUMP_T[l]): dict(points=int((pos == l).sum()), learners=int(len(set(grp[pos == l].tolist())))) for l in range(len(R13.DUMP_T))}
    for alpha in (0.0, 1.0, 6.0):
        J = {}
        for i, l in pts:
            s, f, last, att = state(qn[i], rn[i], R13.DUMP_T[l], Ks); p, V, passed = judge(P, alpha, s, f, last, att); J[(i, l)] = (p[:K], V[:K], passed[:K])
        rng = np.random.default_rng(7); G = {}; rootshare = []; opened = []; fb = []
        for i, l in pts:
            idx = np.flatnonzero(~seen[i, l]); passed = J[(i, l)][2]
            om = ~((A[:, idx] & ~passed[:, None]).any(0)); od = ~((Adp[:, idx] & ~passed[:, None]).any(0))
            fb.append(not om.any()); m_ = int(om.sum()) if om.any() else len(idx); opened.append(m_ / len(idx))
            if om.any(): rootshare.append(float(roots[idx[om]].mean()))
            G[(i, l)] = dict(none=[idx], map=[idx[om] if om.any() else idx], dp=[idx[od] if od.any() else idx],
                             rand=[rng.choice(idx, m_, replace=False) for _ in range(10)], easy=[idx[np.argsort(-kcrate[idx], kind='stable')[:m_]]],
                             roots=[idx[roots[idx]] if roots[idx].any() else idx], mid=[idx[np.argsort(np.abs(kcrate[idx] - TAU), kind='stable')[:m_]]])
        R = dict(map_gate_fallback=float(np.mean(fb)), map_gate_open_share=float(np.mean(opened)), roots_share_of_opened=float(np.mean(rootshare)),
                 roots_share_of_candidates=float(np.mean([roots[np.flatnonzero(~seen[i, l])].mean() for i, l in pts])))
        # descriptives roots vs non-roots: judge P, |P - tau|, control (seed 0) calibration
        pj = {True: [], False: []}; cal = {True: [], False: []}
        for i, l in pts:
            idx = np.flatnonzero(~seen[i, l]); pjv = J[(i, l)][0][idx]; pc = M[(probe_conds[0], 0)][0][i, l, idx]
            for rt in (True, False):
                s_ = roots[idx] == rt
                if s_.any(): pj[rt] += pjv[s_].tolist(); cal[rt] += (pc[s_] - pjv[s_]).tolist()
        R['roots_vs_nonroots'] = {('roots' if rt else 'nonroots'): dict(judge_p=float(np.mean(pj[rt])), judge_abs_dist_tau=float(np.mean(np.abs(np.array(pj[rt]) - TAU))),
                                                                       share_within_0_05_of_tau=float(np.mean(np.abs(np.array(pj[rt]) - TAU) < 0.05)), control_minus_judge=float(np.mean(cal[rt])),
                                                                       control_abs_err=float(np.mean(np.abs(cal[rt])))) for rt in (True, False)}
        for rule in ('gain', 'target'):
            Q = {}
            for key in M:
                Ptr, Dtr = M[key]
                for g in GATES:
                    v = np.zeros(len(pts))
                    for t_, (i, l) in enumerate(pts):
                        idx = G[(i, l)]['none'][0]; ps, V, _ = J[(i, l)]; vals = []
                        for cand in G[(i, l)][g]:
                            k = cand[np.argmin(np.abs(Ptr[i, l, cand] - TAU))] if rule == 'target' else cand[np.argmax(Dtr[i, l, cand])]
                            vals.append(np.abs(ps[k] - TAU) - np.abs(ps[idx] - TAU).min() if rule == 'target' else V[idx].max() - V[k])
                        v[t_] = np.mean(vals)
                    Q[(key, g)] = v
            # anchors without a tracer: random choice and the KC-rate rule
            vr = []; vk = []
            for i, l in pts:
                idx = G[(i, l)]['none'][0]; ps, V, _ = J[(i, l)]
                if rule == 'target':
                    vr.append(np.mean(np.abs(ps[idx] - TAU)) - np.abs(ps[idx] - TAU).min()); k = idx[np.argmin(np.abs(kcrate[idx] - TAU))]; vk.append(np.abs(ps[k] - TAU) - np.abs(ps[idx] - TAU).min())
                else:
                    vr.append(V[idx].max() - V[idx].mean()); k = idx[np.argmin(np.abs(kcrate[idx] - TAU))]; vk.append(V[idx].max() - V[k])
            ug, gi = np.unique(grp, return_inverse=True); NG = len(ug); cnt = np.bincount(gi, minlength=NG)
            GS = {k_: np.bincount(gi, weights=v, minlength=NG) for k_, v in Q.items()}
            res = dict(anchors=dict(random=float(np.mean(vr)), kc_rate_rule=float(np.mean(vk)), oracle=0.0), families={})
            if ('reference', 0) in M: res['anchors']['pfa_reference'] = {g: float(Q[(('reference', 0), g)].mean()) for g in GATES}
            for fam, conds in fams.items():
                means = {f'{c}|{g}|{rep}': float(Q[((c, rep), g)].mean()) for c in conds for g in GATES for rep in range(3)}
                sd = float(np.sqrt(np.mean([np.var([means[f'{c}|none|{rep}'] for rep in range(3)], ddof=1) for c in conds])))
                ctrl = conds[0]; base_loss = np.mean([means[f'{ctrl}|none|{rep}'] for rep in range(3)])
                comps = {}
                for c in conds[1:]: comps[f'input {c} - {ctrl}'] = ((c, 'none'), (ctrl, 'none'))
                for a_, b_ in ((conds[1], conds[2]),) + (((conds[3], conds[4]),) if len(conds) > 4 else ()): comps[f'edges {a_} - {b_}'] = ((a_, 'none'), (b_, 'none'))
                gm = conds[3] if len(conds) > 4 else conds[1]                      # model whose input is the gate graph
                for g in GATES[1:]: comps[f'gate {g} - none (control)'] = ((ctrl, g), (ctrl, 'none'))
                for g in ('dp', 'rand', 'easy', 'roots', 'mid'): comps[f'gate map - {g} (control)'] = ((ctrl, 'map'), (ctrl, g))
                comps['gate map (control) - input map'] = ((ctrl, 'map'), (gm, 'none'))
                for g in ('easy', 'map', 'roots', 'mid'): comps[f'input map + gate {g} - input map'] = ((gm, g), (gm, 'none'))
                comps['input map + easy gate - control + easy gate'] = ((gm, 'easy'), (ctrl, 'easy'))
                B = 2000; rb = np.random.default_rng(0); eff = {k_: [] for k_ in comps}; effsd = {k_: [] for k_ in comps}; sdb = []; slopes = []; slopes_m = []
                x15 = np.array([AUC[(c, rep)] for c in conds for rep in range(3)])
                for _ in range(B):
                    ii = rb.integers(0, NG, NG); cc = cnt[ii].sum()
                    mm = {k_: GS[k_][ii].sum() / cc for k_ in GS if k_[0][0] in conds}
                    sdr = np.sqrt(np.mean([np.var([mm[((c, rep), 'none')] for rep in range(3)], ddof=1) for c in conds])); sdb.append(sdr)
                    for k_, (a_, b_) in comps.items():
                        sa = rb.integers(0, 3, 3); sb = rb.integers(0, 3, 3)
                        e = np.mean([mm[((a_[0], s), a_[1])] for s in sa]) - np.mean([mm[((b_[0], s), b_[1])] for s in sb]); eff[k_].append(e); effsd[k_].append(e / sdr)
                    y15 = np.array([mm[((c, rep), 'none')] for c in conds for rep in range(3)]); slopes.append(np.polyfit(x15, y15, 1)[0])
                    slopes_m.append(np.polyfit(x15.reshape(-1, 3).mean(1), y15.reshape(-1, 3).mean(1), 1)[0])
                E = {}
                for k_, (a_, b_) in comps.items():
                    m_ = np.mean([means[f'{a_[0]}|{a_[1]}|{s}'] for s in range(3)]) - np.mean([means[f'{b_[0]}|{b_[1]}|{s}'] for s in range(3)])
                    lo, hi = np.quantile(eff[k_], [0.025, 0.975]); slo, shi = np.quantile(effsd[k_], [0.025, 0.975])
                    E[k_] = dict(mean=float(m_), lo=float(lo), hi=float(hi), relative=float(m_ / base_loss), in_seed_sd=float(m_ / sd), sd_lo=float(slo), sd_hi=float(shi))
                y15 = np.array([means[f'{c}|none|{rep}'] for c in conds for rep in range(3)]); b15 = float(np.polyfit(x15, y15, 1)[0]); bm = float(np.polyfit(x15.reshape(-1, 3).mean(1), y15.reshape(-1, 3).mean(1), 1)[0])
                def dd(bs): return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
                tr15 = dict(slope_15=b15, slope_15_ci=dd(slopes), slope_inputs=bm, slope_inputs_ci=dd(slopes_m), seed_sd=sd, seed_sd_ci=dd(sdb),
                            delta_15=sd / abs(b15), delta_15_ci=[float(np.quantile(np.array(sdb) / np.abs(slopes), q_)) for q_ in (0.025, 0.975)],
                            delta_inputs=sd / abs(bm), delta_inputs_ci=[float(np.quantile(np.array(sdb) / np.abs(slopes_m), q_)) for q_ in (0.025, 0.975)])
                # effects by position (control - input map, gate map) for the probe family
                bypos = {}
                for l in range(len(R13.DUMP_T)):
                    s_ = pos == l
                    if s_.sum() < 20: continue
                    bypos[str(R13.DUMP_T[l])] = {k_: float(np.mean([Q[((a_[0], s), a_[1])][s_].mean() for s in range(3)]) - np.mean([Q[((b_[0], s), b_[1])][s_].mean() for s in range(3)]))
                                                for k_, (a_, b_) in comps.items() if k_.startswith(('input', 'gate map - none', 'edges'))}
                res['families'][fam] = dict(means=means, seed_sd=sd, control_loss=float(base_loss), effects=E, translation=tr15, by_position=bypos)
            if rule == 'target' and fams.get('probe'):
                c0 = fams['probe'][0]; Pm = M[(c0, 0)][0]; noise = {}; nb = []
                for s_ in (0.0, 0.1, 0.2, 0.3, 0.5, 0.8):
                    regs = []; aucs = []
                    for d in range(3):
                        Pn = SG(LG(np.clip(np.nan_to_num(Pm, nan=0.5), 1e-6, 1 - 1e-6)) + np.random.default_rng(100 + d).normal(0, s_, Pm.shape)) if s_ > 0 else Pm
                        v = np.array([np.abs(J[(i, l)][0][G[(i, l)]['none'][0][np.argmin(np.abs(Pn[i, l, G[(i, l)]['none'][0]] - TAU))]] - TAU) - np.abs(J[(i, l)][0][G[(i, l)]['none'][0]] - TAU).min() for i, l in pts])
                        regs.append(v); aucs.append(first_auc(BASE[(c0, 0)], s_, 100 + d))
                    noise[str(s_)] = dict(auc=float(np.mean(aucs)), regret=float(np.mean(regs)), v=np.mean(regs, 0))
                xs = np.array([v['auc'] for v in noise.values()]); b = float(np.polyfit(xs, [v['regret'] for v in noise.values()], 1)[0])
                rb2 = np.random.default_rng(1); bs = []
                for _ in range(1000):
                    ii = rb2.integers(0, NG, NG); cc = cnt[ii].sum()
                    ys = [np.bincount(gi, weights=v['v'], minlength=NG)[ii].sum() / cc for v in noise.values()]; bs.append(np.polyfit(xs, ys, 1)[0])
                sdp = res['families']['probe']['seed_sd']
                res['noise'] = dict(levels={k_: dict(auc=v['auc'], regret=v['regret']) for k_, v in noise.items()}, slope=b, slope_ci=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                                    delta=sdp / abs(b), delta_ci=sorted([float(sdp / abs(np.quantile(bs, 0.025))), float(sdp / max(abs(np.quantile(bs, 0.975)), 1e-9))]))
            R[rule] = res
        out[f'alpha_{alpha:g}'] = R
        print(corpus, alpha, json.dumps({rule: {fam: {k_: (round(v['mean'], 4), round(v['lo'], 4), round(v['hi'], 4), round(v['in_seed_sd'], 1)) for k_, v in x['effects'].items()} for fam, x in R[rule]['families'].items()} for rule in ('gain', 'target')})[:6000],
              {k: R[k] for k in ('map_gate_fallback', 'map_gate_open_share', 'roots_share_of_opened', 'roots_share_of_candidates')}, flush=True)
        json.dump(out, open(f'{OUT}/decision_{corpus}.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
