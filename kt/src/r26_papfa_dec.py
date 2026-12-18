"""Release 12.0.0: next-KC decisions on Junyi judged by a simulator WITH structure between KCs (reviewer report on V8, M6).

The four simulators of releases 5.0.0-11.0.0 have no structure between KCs, so they can reward a graph only through the
tracer's predictions. Here the judge is PA-PFA (r26_papfa.py), the causal PFA plus the learner's passed and attempted
shares on the prerequisites of the target KC in the published Junyi map, fitted to the training learners. Under PA-PFA a
choice also changes the predicted success on the KC's successors in the map, so a graph can matter for the decision.

Quantities at a decision point (history up to position t, answers before the decision only):
  P_sim(j)    PA-PFA probability of a correct answer on j;
  V(k)        expected one-step increase of the summed success probability over ALL KCs after practising k:
              V(k) = sum_y P(y | k) [sum_j P_sim(j | h + (k, y))] - sum_j P_sim(j | h)
              (own learning on k, and the passed/attempted shares of k's successors). The global-practice terms are
              held fixed: they proxy the learner's ability, and letting them move would reward any KC the learner is
              likely to answer correctly, because a success raises every KC's predicted success through them.
Quality of a choice, both against the best candidate among all unattempted KCs (so that a gate can only help by
choosing better, never by shrinking the reference set):
  target rule regret     |P_sim(chosen) - 0.65| - min_k |P_sim(k) - 0.65|
  gain rule shortfall    max_k V(k) - V(chosen)
Decision models (probe at 25%, subsample 0): control seeds 0 and 100 and the support graph (runs_r24/dec), and the
published map as tracer input (runs_r26/dec, map_emb, seed 0). Decision points and candidate sets as r25_pfa_sim.py
(first 400 test learners, positions 10, 25, 50, 100, 150; all unattempted KCs and the curriculum window).
Policies: rule (target: tracer P closest to 0.65; gain: tracer's own one-step gain) x gate (none; passed gate on the map,
which keeps the candidates whose map prerequisites all have their last two answers correct; passed gate on DP(map)).
Judges: PA-PFA as fitted (alpha = 1) and with its prerequisite coefficients scaled by alpha = 6 (the scale at which the
corpus-matched world reaches the out-of-order contrast of the DBE-based worlds; r26_papfa.py).
Intervals: learner-clustered bootstrap (2,000 draws) of the paired difference in mean quality.
Output: results_r26/papfa_dec_junyi.json
"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load, rewire, FKGKT3
from r14_controls import first_encounter_rank
import r13_controls as R13, r22_decisions as RD, r24_gain_real as GR
from train import seqs
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r26'
TAU = 0.65; SG = lambda z: 1 / (1 + np.exp(-z))


def state(q, r, t, K):
    s = np.zeros(K); f = np.zeros(K); last = np.zeros((K, 2), int); att = np.zeros(K, bool)
    for j in range(t + 1):
        k = q[j]
        if k >= K: break
        y = r[j]
        if y: s[k] += 1
        else: f[k] += 1
        last[k] = (last[k, 1], y); att[k] = True
    return s, f, last, att


def judge(P, alpha, s, f, last, att):
    A = P['A'] > 0; K = A.shape[0]; npre = A.sum(0).astype(float); Af = A.astype(float)
    passed = (last.sum(1) == 2); S, F = s.sum(), f.sum()
    pp = np.where(npre > 0, passed.astype(float) @ Af / np.maximum(npre, 1), 0.0)
    pa = np.where(npre > 0, att.astype(float) @ Af / np.maximum(npre, 1), 0.0)
    gl = lambda S_, F_: P['w'][0] * np.log1p(S_) + P['w'][1] * np.log1p(F_) + P['w'][2] * (S_ + 1) / (S_ + F_ + 2)
    own = P['b0'] + P['beta'] + P['gam'] * np.log1p(s) + P['rho'] * np.log1p(f)
    pre = alpha * (P['eta'][0] * pp + P['eta'][1] * pa)
    z = own + gl(S, F) + pre; p = SG(z); base = p.sum()
    V = np.zeros(K)
    for y in (1, 0):
        dg = 0.0                                                                         # global terms proxy ability: held fixed
        dpass = ((last[:, 1] == 1) & (y == 1)).astype(float) - passed.astype(float)      # change of k's passed status
        datt = 1.0 - att.astype(float)
        dsucc = alpha * (P['eta'][0] * dpass[:, None] + P['eta'][1] * datt[:, None]) * Af / np.maximum(npre, 1)[None, :]
        Z = z[None, :] + dg + dsucc                                                      # [k, j]
        downk = P['gam'] * (np.log1p(s + y) - np.log1p(s)) + P['rho'] * (np.log1p(f + 1 - y) - np.log1p(f))
        Z[np.arange(K), np.arange(K)] += downk
        py = p if y == 1 else 1 - p
        V += py * (SG(Z).sum(1) - base)
    return p, V, passed


def boot(d, groups, B=2000, seed=0):
    rng = np.random.default_rng(seed); g = np.asarray(groups); ug = np.unique(g); d = np.asarray(d, float)
    sums = np.array([d[g == u].sum() for u in ug]); cnt = np.array([(g == u).sum() for u in ug])
    est = d.mean(); bs = []
    for _ in range(B):
        i = rng.integers(0, len(ug), len(ug)); bs.append(sums[i].sum() / cnt[i].sum())
    lo, hi = np.quantile(bs, [0.025, 0.975]); return dict(mean=float(est), lo=float(lo), hi=float(hi))


def main():
    c = 'junyi'; Pz = np.load(f'{OUT}/papfa_map.npz'); P = {k: Pz[k] for k in Pz.files}; P['b0'] = float(P['b0'])
    Ks = len(P['beta']); df = load(c, 0.25, 0); K = int(df.kc.max()) + 1
    q, r, _ = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q)); qn = np.where(q.numpy() >= K, Ks, q.numpy()); rn = r.numpy()
    M = {}
    for nm, (cond, rep) in {'ctrl0': ('empty', 0), 'ctrl1': ('empty', 1), 'graph0': ('support', 0)}.items():
        m, _ = GR.model(c, cond, rep, K); M[nm] = GR.scores(m, q, r, K, n)
    mp = f'{ROOT}/runs_r26/dec/{c}__f25__s0__map_emb__steps.pt'
    if os.path.exists(mp):
        m = FKGKT3(K, np.zeros((K, K), np.float32), recency=False); m.load_state_dict(torch.load(mp)); m.eval()
        M['map0'] = GR.scores(m, q, r, K, n)
    seen = np.load(f'{ROOT}/runs_r13/{c}__f25__s0__empty__steps_cand.npz')['seen'][:, :, :K]
    rank = first_encounter_rank(df[df.split == 'train'], K)[:K]; rank = np.where(np.isfinite(rank), rank, 10.0)
    cur = RD.current_kc(c, n); win, _ = RD.candidate_sets(seen, cur, rank, None)
    ok = ~np.isnan(M['graph0'][0][..., 0])
    Amap = (P['A'] > 0)[:K, :K]; Adp = rewire(P['A'].astype(np.float32), seed=1000)[0][:K, :K] > 0
    out = dict(K=K, eta=P['eta'].tolist(), models=list(M))
    for alpha in (1.0, 6.0):
        J = {}
        for i, l in zip(*np.nonzero(ok)):
            s, f, last, att = state(qn[i], rn[i], R13.DUMP_T[l], Ks); p, V, passed = judge(P, alpha, s, f, last, att)
            J[(i, l)] = (p[:K], V[:K], passed[:K])
        res = {}
        for sname, cset in (('all', ~seen), ('window', win)):
            pts = [(i, l) for i, l in zip(*np.nonzero((cset.sum(2) >= 2) & ok))]
            R = {'points': len(pts), 'learners': len({i for i, _ in pts})}
            for rule in ('target', 'gain'):
                Q = {}
                for nm in M:
                    Ptr, Dtr = M[nm]
                    for gate in ('none', 'map', 'dp'):
                        if gate != 'none' and nm not in ('ctrl0', 'ctrl1'): continue
                        v = []; blocked = []
                        for i, l in pts:
                            idx = np.flatnonzero(cset[i, l]); ps, V, passed = J[(i, l)]; cand = idx
                            if gate != 'none':
                                G = Amap if gate == 'map' else Adp
                                op = ~((G[:, idx] & ~passed[:, None]).any(0)); cand = idx[op] if op.any() else idx
                            k = cand[np.argmin(np.abs(Ptr[i, l, cand] - TAU))] if rule == 'target' else cand[np.argmax(Dtr[i, l, cand])]
                            v.append(np.abs(ps[k] - TAU) - np.abs(ps[idx] - TAU).min() if rule == 'target' else V[idx].max() - V[k])
                            blocked.append(bool((Amap[:, k] & ~passed).any()))
                        Q[f'{nm}|{gate}'] = (np.array(v), np.array(blocked))
                grp = [i for i, _ in pts]
                rr = {k: dict(quality=float(v.mean()), blocked=float(b.mean())) for k, (v, b) in Q.items()}
                d = lambda a, b: boot(Q[a][0] - Q[b][0], grp)
                rr['seed: ctrl1 - ctrl0'] = d('ctrl1|none', 'ctrl0|none')
                rr['input G: graph0 - ctrl0'] = d('graph0|none', 'ctrl0|none')
                if 'map0' in M: rr['input map: map0 - ctrl0'] = d('map0|none', 'ctrl0|none')
                rr['gate map: ctrl0|map - ctrl0|none'] = d('ctrl0|map', 'ctrl0|none')
                rr['gate map vs DP: ctrl0|map - ctrl0|dp'] = d('ctrl0|map', 'ctrl0|dp')
                rr['gate map, seed 1: ctrl1|map - ctrl1|none'] = d('ctrl1|map', 'ctrl1|none')
                R[rule] = rr
            res[sname] = R
        out[f'alpha_{alpha:g}'] = res
        print(alpha, json.dumps({s: {rl: {k: v for k, v in res[s][rl].items() if ':' in k} for rl in ('target', 'gain')} for s in res}, indent=0)[:3000], flush=True)
        json.dump(out, open(f'{OUT}/papfa_dec_junyi.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
