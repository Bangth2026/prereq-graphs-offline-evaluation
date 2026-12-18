"""Release 13.0.0: the decision ladder on Junyi (reviewer report on V1, M2, M5, M6, minor 12).

Extends r26_papfa_dec.py:
  * Decision models: the probe at 25% of the training learners (subsample 0) with THREE training seeds for each of five
    inputs at entry point (E) only (like for like): control (empty graph), the support graph G, DP(G), the published map
    and DP(map). Seeds 0, 100, 200 (rep 0, 1, 2). Sources: runs_r24/dec (control rep 0, 1), runs_r26/dec (map rep 0),
    runs_r27/dec (the rest).
  * Judges: PA-PFA with the map at prerequisite strength alpha = 0 (the causal PFA: no structure between KCs), 1 (as
    fitted) and 6 (stress test).
  * Gates on the candidate set, applied to every decision model: none; passed gate on the map; passed gate on DP(map)
    (same numbers of prerequisites and successors per KC); a RANDOM gate that opens as many candidates as the map gate
    opens at that decision point, drawn uniformly (mean over 20 draws); an EASY gate that opens the same number of
    candidates, those with the highest proportion correct among the training learners (a difficulty filter that needs no
    map). If the map gate opens nothing, every gate falls back to all candidates; the fallback rate is reported.
  * Effects in decision units: mean over the three seeds of a condition minus mean over the three control seeds, with a
    two-level bootstrap interval (learners resampled as clusters, seeds resampled within each condition; 2,000 draws).
    Seed SD: pooled within-condition SD of mean quality over the five inputs x three seeds (10 df).
  * Decision SESOI at fixed training size (M2.2): (a) across the 15 decision models, which share training size and
    subsample and differ in input and seed, the OLS slope b of mean quality (no gate) on first-attempt test AUC;
    (b) noise injection: Gaussian noise of SD s on the logit of every prediction of one model (control, seed 0),
    s in {0, 0.1, 0.2, 0.3, 0.5, 0.8}, applied identically to its test predictions (AUC) and to its candidate
    predictions (target-rule regret); slope of regret on AUC. delta_dec = seed SD / |b| per judge and rule.
Output: results_r27/decision_ladder_junyi.json (and cached candidate scores in results_r27/dec_scores/)
"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load, rewire, FKGKT3
from r14_controls import first_encounter_rank
import r13_controls as R13, r22_decisions as RD, r24_gain_real as GR
from r26_papfa_dec import state, judge
from train import seqs
from sklearn.metrics import roc_auc_score
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r27'; CACHE = f'{OUT}/dec_scores'
os.makedirs(CACHE, exist_ok=True); TAU = 0.65; SG = lambda z: 1 / (1 + np.exp(-z)); LG = lambda p: np.log(p / (1 - p))
CONDS = ('empty', 'support_emb', 'dp_emb', 'map_emb', 'map_dp_emb')


def path_of(cond, rep):
    tag = f'junyi__f25__s0__{cond}' + (f'__rep{rep}' if rep else '') + '__steps'
    for d in ('runs_r27/dec', 'runs_r26/dec', 'runs_r24/dec'):
        if os.path.exists(f'{ROOT}/{d}/{tag}.pt'): return f'{ROOT}/{d}/{tag}', tag
    raise FileNotFoundError(tag)


def model_scores(cond, rep, q, r, K, n):
    base, tag = path_of(cond, rep); cp = f'{CACHE}/{tag}.npz'
    if os.path.exists(cp): z = np.load(cp); return z['P'], z['D'], tag
    m = FKGKT3(K, np.zeros((K, K), np.float32), recency=False); m.load_state_dict(torch.load(f'{base}.pt')); m.eval()
    P, D = GR.scores(m, q, r, K, n); np.savez_compressed(cp, P=P, D=D); return P, D, tag


def first_auc(cond, rep, noise=0.0, seed=0):
    base, _ = path_of(cond, rep); z = np.load(f'{base}_pred.npz'); m = z['new'].astype(bool); p = z['p'][m].astype(float); y = z['y'][m]
    if noise > 0: p = SG(LG(np.clip(p, 1e-6, 1 - 1e-6)) + np.random.default_rng(seed).normal(0, noise, len(p)))
    return float(roc_auc_score(y, p))


def boot2(Qa, Qb, groups, B=2000, seed=0):
    """Qa, Qb: [seeds, points] quality of two conditions. Two-level bootstrap of mean(Qa) - mean(Qb)."""
    rng = np.random.default_rng(seed); g = np.asarray(groups); ug, gi = np.unique(g, return_inverse=True); G = len(ug)
    Sa = np.stack([np.bincount(gi, weights=x, minlength=G) for x in Qa]); Sb = np.stack([np.bincount(gi, weights=x, minlength=G) for x in Qb])
    cnt = np.bincount(gi, minlength=G); est = Qa.mean() - Qb.mean(); bs = []
    for _ in range(B):
        i = rng.integers(0, G, G); c = cnt[i].sum()
        sa = rng.integers(0, len(Qa), len(Qa)); sb = rng.integers(0, len(Qb), len(Qb))
        bs.append(Sa[sa][:, i].sum(1).mean() / c - Sb[sb][:, i].sum(1).mean() / c)
    lo, hi = np.quantile(bs, [0.025, 0.975]); return dict(mean=float(est), lo=float(lo), hi=float(hi))


def main():
    Pz = np.load(f'{ROOT}/results_r26/papfa_map.npz'); P = {k: Pz[k] for k in Pz.files}; P['b0'] = float(P['b0'])
    Ks = len(P['beta']); df = load('junyi', 0.25, 0); K = int(df.kc.max()) + 1
    q, r, _ = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q)); qn = np.where(q.numpy() >= K, Ks, q.numpy()); rn = r.numpy()
    M = {}; AUC = {}
    for c in CONDS:
        for rep in range(3):
            Pm, Dm, tag = model_scores(c, rep, q, r, K, n); M[(c, rep)] = (Pm, Dm); AUC[(c, rep)] = first_auc(c, rep)
            print('scores', tag, round(AUC[(c, rep)], 4), flush=True)
    seen = np.load(f'{ROOT}/runs_r13/junyi__f25__s0__empty__steps_cand.npz')['seen'][:, :, :K]
    tr = df[df.split == 'train']; rank = first_encounter_rank(tr, K)[:K]; rank = np.where(np.isfinite(rank), rank, 10.0)
    kcrate = tr.groupby('kc').correct.mean().reindex(range(K)).fillna(tr.correct.mean()).values
    cur = RD.current_kc('junyi', n); win, _ = RD.candidate_sets(seen, cur, rank, None)
    ok = np.ones(seen.shape[:2], bool)
    for key in M: ok &= ~np.isnan(M[key][0][..., 0])
    Amap = (P['A'] > 0)[:K, :K]; Adp = rewire(P['A'].astype(np.float32), seed=1000)[0][:K, :K] > 0
    out = dict(K=K, auc_first={f'{c}|{rep}': v for (c, rep), v in AUC.items()}, conds=CONDS)
    for alpha in (0.0, 1.0, 6.0):
        J = {}
        for i, l in zip(*np.nonzero(ok)):
            s, f, last, att = state(qn[i], rn[i], R13.DUMP_T[l], Ks); p, V, passed = judge(P, alpha, s, f, last, att)
            J[(i, l)] = (p[:K], V[:K], passed[:K])
        res = {}
        for sname, cset in (('all', ~seen), ('window', win)):
            pts = [(i, l) for i, l in zip(*np.nonzero((cset.sum(2) >= 2) & ok))]; grp = [i for i, _ in pts]
            R = {'points': len(pts), 'learners': len(set(grp))}
            # open sets of the gates at each point (shared by every model)
            gates = {}; fb = []; nopen = []
            rng = np.random.default_rng(7)
            for i, l in pts:
                idx = np.flatnonzero(cset[i, l]); passed = J[(i, l)][2]
                om = ~((Amap[:, idx] & ~passed[:, None]).any(0)); od = ~((Adp[:, idx] & ~passed[:, None]).any(0))
                fb.append(not om.any()); m_ = int(om.sum()) if om.any() else len(idx); nopen.append(m_ / len(idx))
                easy = idx[np.argsort(-kcrate[idx], kind='stable')[:m_]]
                rand = [rng.choice(idx, m_, replace=False) for _ in range(20)]
                gates[(i, l)] = dict(none=[idx], map=[idx[om] if om.any() else idx], dp=[idx[od] if od.any() else idx], rand=rand, easy=[easy])
            R['map_gate_fallback'] = float(np.mean(fb)); R['map_gate_open_share'] = float(np.mean(nopen))
            for rule in ('target', 'gain'):
                Q = {}
                for key in M:
                    Ptr, Dtr = M[key]
                    for gname in ('none', 'map', 'dp', 'rand', 'easy'):
                        v = np.zeros(len(pts))
                        for t_, (i, l) in enumerate(pts):
                            idx = gates[(i, l)]['none'][0]; ps, V, _ = J[(i, l)]; vals = []
                            for cand in gates[(i, l)][gname]:
                                k = cand[np.argmin(np.abs(Ptr[i, l, cand] - TAU))] if rule == 'target' else cand[np.argmax(Dtr[i, l, cand])]
                                vals.append(np.abs(ps[k] - TAU) - np.abs(ps[idx] - TAU).min() if rule == 'target' else V[idx].max() - V[k])
                            v[t_] = np.mean(vals)
                        Q[(key, gname)] = v
                QA = lambda c, g: np.stack([Q[((c, rep), g)] for rep in range(3)])
                means = {f'{c}|{g}|{rep}': float(Q[((c, rep), g)].mean()) for c in CONDS for g in ('none', 'map', 'dp', 'rand', 'easy') for rep in range(3)}
                within = [np.var([means[f'{c}|none|{rep}'] for rep in range(3)], ddof=1) for c in CONDS]
                sd_seed = float(np.sqrt(np.mean(within)))
                rr = dict(means=means, seed_sd=sd_seed)
                eff = {}
                for c in CONDS[1:]: eff[f'input {c} - empty'] = boot2(QA(c, 'none'), QA('empty', 'none'), grp)
                eff['edges G - DP(G)'] = boot2(QA('support_emb', 'none'), QA('dp_emb', 'none'), grp)
                eff['edges map - DP(map)'] = boot2(QA('map_emb', 'none'), QA('map_dp_emb', 'none'), grp)
                for g in ('map', 'dp', 'rand', 'easy'): eff[f'gate {g} - none (control)'] = boot2(QA('empty', g), QA('empty', 'none'), grp)
                for g in ('dp', 'rand', 'easy'): eff[f'gate map - {g} (control)'] = boot2(QA('empty', 'map'), QA('empty', g), grp)
                eff['gate map (control) - input map'] = boot2(QA('empty', 'map'), QA('map_emb', 'none'), grp)
                eff['gate map + input map - none'] = boot2(QA('map_emb', 'map'), QA('empty', 'none'), grp)
                for k_, v_ in eff.items(): v_['in_seed_sd'] = v_['mean'] / sd_seed if sd_seed > 0 else None
                rr['effects'] = eff
                # fixed-size calibration across the 15 models (no gate)
                x = np.array([AUC[k] for k in M]); y = np.array([Q[(k, 'none')].mean() for k in M])
                X = np.c_[np.ones_like(x), x]; beta, *_ = np.linalg.lstsq(X, y, rcond=None); res_ = y - X @ beta
                se = float(np.sqrt(res_ @ res_ / (len(x) - 2) / ((x - x.mean()) ** 2).sum()))
                rr['fixed_size_slope'] = dict(b=float(beta[1]), se=se, n=len(x), r=float(np.corrcoef(x, y)[0, 1]),
                                              delta_dec=float(sd_seed / abs(beta[1])) if beta[1] != 0 else None)
                R[rule] = rr
            # noise injection on the control (seed 0), target rule
            Pm = M[('empty', 0)][0]; noise = {}
            for s_ in (0.0, 0.1, 0.2, 0.3, 0.5, 0.8):
                aucs = []; regs = []
                for d in range(3):
                    rng2 = np.random.default_rng(100 + d)
                    Pn = SG(LG(np.clip(np.nan_to_num(Pm, nan=0.5), 1e-6, 1 - 1e-6)) + rng2.normal(0, s_, Pm.shape)) if s_ > 0 else Pm
                    v = []
                    for i, l in pts:
                        idx = np.flatnonzero(cset[i, l]); ps = J[(i, l)][0]; k = idx[np.argmin(np.abs(Pn[i, l, idx] - TAU))]
                        v.append(np.abs(ps[k] - TAU) - np.abs(ps[idx] - TAU).min())
                    regs.append(float(np.mean(v))); aucs.append(first_auc('empty', 0, s_, 100 + d))
                noise[str(s_)] = dict(auc=float(np.mean(aucs)), regret=float(np.mean(regs)))
            xs = np.array([v['auc'] for v in noise.values()]); ys = np.array([v['regret'] for v in noise.values()])
            b = float(np.polyfit(xs, ys, 1)[0])
            R['noise_injection_target'] = dict(levels=noise, slope=b, delta_dec=float(R['target']['seed_sd'] / abs(b)) if b != 0 else None)
            res[sname] = R
            print('alpha', alpha, sname, {rule: {k: (round(v['mean'], 4), round(v['lo'], 4), round(v['hi'], 4), round(v['in_seed_sd'] or 0, 2)) for k, v in R[rule]['effects'].items()} for rule in ('target', 'gain')},
                  {rule: (round(R[rule]['seed_sd'], 4), R[rule]['fixed_size_slope']) for rule in ('target', 'gain')}, R['noise_injection_target'], R['map_gate_fallback'], flush=True)
        out[f'alpha_{alpha:g}'] = res
        json.dump(out, open(f'{OUT}/decision_ladder_junyi.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
