"""Release 11.0.0: next-KC decisions on the real corpora judged by a simulator with KC-specific learning and no
look-ahead, and judged by quality rather than agreement (reviewer report on V7, M6(a) and M6(b); report 1, point 6).

Simulator ("causal PFA"). P(correct on k) = sigmoid(beta_k + gamma_k log(1 + s_k) + rho_k log(1 + f_k)
                                                     + w1 log(1 + S) + w2 log(1 + F) + w3 (S + 1) / (S + F + 2)),
  s_k, f_k the learner's earlier successes and failures on KC k, S, F those on all KCs (performance factors analysis,
  Pavlik et al. 2009, with the global-practice terms of Section 4.5 as a learner-ability proxy). Fitted by L2-penalised
  logistic regression (C = 1) on every interaction of the TRAINING learners of the corpus (all of them), each with the
  counts of that learner's earlier interactions only. Applied to a test learner at a decision point, it uses only the
  learner's answers before that point: no test answer is used to fit it and none after the decision point to apply it.
  It has learning specific to a KC (gamma_k, rho_k), so it can score the gain rule; it has no structure between KCs.
Decision models, points and candidate sets: those of r24_gain_real.py (probe at 25%, subsample 0; control with seeds 0
  and 100, support graph with seed 0; first 400 test learners at positions 10, 25, 50, 100 and 150; all unattempted
  KCs and the curriculum window).
Quality of a choice.
  target rule  regret |P_sim(chosen) - 0.65| - min_k |P_sim(k) - 0.65| over the candidates;
  gain rule    shortfall max_k G_sim(k) - G_sim(chosen), with G_sim(k) = P_sim(k) P'_sim(k | 1) + (1 - P_sim(k))
               P'_sim(k | 0) - P_sim(k), the simulator's expected one-step increase of success on k after practising k;
  acceptable   a choice whose regret (shortfall) is at most delta, delta = 0.01 and 0.02 for both rules; reported: the share of acceptable choices of each model, the share of decision points at
               which both models of a pair choose acceptably, and, as before, the share at which they choose the same KC.
Effects: graph (seed 0) - control (seed 0) on regret, against the seed difference control (seed 100) - control (seed 0);
  per corpus and the mean over corpora, with t intervals over corpora.
Output: results_r25/pfa_sim.json
"""
import os, sys, json, numpy as np, scipy.sparse as sp
from scipy.stats import t as tdist
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load
from r14_controls import first_encounter_rank
import r13_controls as R13
import r22_decisions as RD
import r24_gain_real as GR
from train import seqs
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r25'; os.makedirs(OUT, exist_ok=True)
TAU = 0.65; CORPORA = GR.CORPORA
DELTA = {'target': (0.01, 0.02), 'gain': (0.01, 0.02)}


def features(q, r, K):
    """Rows for every interaction of the sequences q, r (numpy [n, T], padding K): KC, s_k, f_k, S, F, y."""
    rows = []
    for i in range(q.shape[0]):
        s = np.zeros(K); f = np.zeros(K); S = F = 0
        for t in range(q.shape[1]):
            k = q[i, t]
            if k >= K: break
            y = r[i, t]; rows.append((k, s[k], f[k], S, F, y))
            if y: s[k] += 1; S += 1
            else: f[k] += 1; F += 1
    return np.array(rows, float)


def design(X, K):
    n = len(X); k = X[:, 0].astype(int); ls = np.log1p(X[:, 1]); lf = np.log1p(X[:, 2]); S, F = X[:, 3], X[:, 4]
    rows = np.repeat(np.arange(n), 3); cols = np.stack([k, K + k, 2 * K + k], 1).ravel(); vals = np.stack([np.ones(n), ls, lf], 1).ravel()
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, 3 * K))
    G = sp.csr_matrix(np.stack([np.log1p(S), np.log1p(F), (S + 1) / (S + F + 2)], 1))
    return sp.hstack([A, G]).tocsr()


class PFA:
    def __init__(s, q, r, K):
        X = features(q, r, K); s.K = K
        s.m = LogisticRegression(C=1.0, max_iter=2000, fit_intercept=True).fit(design(X, K), X[:, 5].astype(int))
        w = s.m.coef_[0]; s.b0 = s.m.intercept_[0]
        s.beta, s.gam, s.rho, s.w = w[:K], w[K:2 * K], w[2 * K:3 * K], w[3 * K:]
        s.n_rows = len(X)

    def logit(s, k, sk, fk, S, F):
        return (s.b0 + s.beta[k] + s.gam[k] * np.log1p(sk) + s.rho[k] * np.log1p(fk)
                + s.w[0] * np.log1p(S) + s.w[1] * np.log1p(F) + s.w[2] * (S + 1) / (S + F + 2))

    def at(s, q, r, t):
        """Counts of a learner's answers at positions 0..t (the history at decision point t)."""
        sk = np.zeros(s.K); fk = np.zeros(s.K)
        for j in range(t + 1):
            k = q[j]
            if k >= s.K: break
            if r[j]: sk[k] += 1
            else: fk[k] += 1
        return sk, fk

    def p_and_gain(s, q, r, t):
        sk, fk = s.at(q, r, t); S, F = sk.sum(), fk.sum(); k = np.arange(s.K)
        sg = lambda z: 1 / (1 + np.exp(-z))
        P = sg(s.logit(k, sk, fk, S, F))
        P1 = sg(s.logit(k, sk + 1, fk, S + 1, F)); P0 = sg(s.logit(k, sk, fk + 1, S, F + 1))
        return P, P * P1 + (1 - P) * P0 - P


def tint(v):
    v = np.asarray(v, float); n = len(v); se = v.std(ddof=1) / np.sqrt(n); q = tdist.ppf(0.975, n - 1)
    return dict(mean=float(v.mean()), lo=float(v.mean() - q * se), hi=float(v.mean() + q * se), pos=int((v > 0).sum()), n=n)


def corpus(c):
    df = load(c, 0.25, 0); K = int(df.kc.max()) + 1
    full = load(c, 1.0, 0); Ks = max(K, int(full.kc.max()) + 1)          # the simulator covers every KC of the corpus
    tq, tr_, _ = seqs(full, Ks, 'train'); sim = PFA(tq.numpy(), tr_.numpy(), Ks)
    q, r, _ = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q)); qn, rn = q.numpy(), r.numpy()
    qn = np.where(qn >= K, Ks, qn)                                       # padding of the decision models -> padding of the simulator
    M = {}
    for cond, rep in (('empty', 0), ('empty', 1), ('support', 0)):
        m, tag = GR.model(c, cond, rep, K); M[(cond, rep)] = GR.scores(m, q, r, K, n)
    seen = np.load(f'{ROOT}/runs_r13/{c}__f25__s0__empty__steps_cand.npz')['seen'][:, :, :K]
    rank = first_encounter_rank(df[df.split == 'train'], K)[:K]; rank = np.where(np.isfinite(rank), rank, 10.0)
    cur = RD.current_kc(c, n); win, _ = RD.candidate_sets(seen, cur, rank, None)
    ok = ~np.isnan(M[('support', 0)][0][..., 0])
    SIM = {}
    for i, l in zip(*np.nonzero(ok)):
        Ps_, Gs_ = sim.p_and_gain(qn[i], rn[i], R13.DUMP_T[l]); SIM[(i, l)] = (Ps_[:K], Gs_[:K])
    res = dict(K=K, sim_rows=sim.n_rows, sim_mean_gamma=float(sim.gam.mean()), sim_mean_rho=float(sim.rho.mean()), sim_w=sim.w.tolist())
    keys = {'ctrl0': ('empty', 0), 'ctrl1': ('empty', 1), 'graph0': ('support', 0)}
    for sname, cset in (('all', ~seen), ('window', win)):
        pts = [(i, l) for i, l in zip(*np.nonzero((cset.sum(2) >= 2) & ok))]
        R = {'points': len(pts)}
        for rule in ('target', 'gain'):
            ch = {}; qual = {}
            for nm, key in keys.items():
                P, D = M[key]; cs = []; qs = []
                for i, l in pts:
                    idx = np.flatnonzero(cset[i, l]); Ps, Gs = SIM[(i, l)]
                    k = idx[np.argmin(np.abs(P[i, l, idx] - TAU))] if rule == 'target' else idx[np.argmax(D[i, l, idx])]
                    if rule == 'target': v = np.abs(Ps[k] - TAU) - np.abs(Ps[idx] - TAU).min()
                    else: v = Gs[idx].max() - Gs[k]
                    cs.append(k); qs.append(v)
                ch[nm] = np.array(cs); qual[nm] = np.array(qs)
            # best possible choice under the simulator and size of the acceptable sets
            acc_size = {}
            for d in DELTA[rule]:
                sz = []
                for i, l in pts:
                    idx = np.flatnonzero(cset[i, l]); Ps, Gs = SIM[(i, l)]
                    v = (np.abs(Ps[idx] - TAU) - np.abs(Ps[idx] - TAU).min()) if rule == 'target' else (Gs[idx].max() - Gs[idx])
                    sz.append(float((v <= d).mean()))
                acc_size[f'{d:g}'] = float(np.mean(sz))
            rr = dict(regret={nm: float(v.mean()) for nm, v in qual.items()}, acceptable_set_share=acc_size,
                      same=dict(seeds=float(np.mean(ch['ctrl0'] == ch['ctrl1'])), crossed=float(np.mean(ch['graph0'] == ch['ctrl1'])),
                                shared=float(np.mean(ch['graph0'] == ch['ctrl0']))),
                      graph_minus_ctrl=float(qual['graph0'].mean() - qual['ctrl0'].mean()),
                      seed_diff=float(qual['ctrl1'].mean() - qual['ctrl0'].mean()))
            for d in DELTA[rule]:
                A = {nm: v <= d for nm, v in qual.items()}
                rr[f'acceptable_{d:g}'] = {nm: float(a.mean()) for nm, a in A.items()}
                rr[f'both_acceptable_{d:g}'] = dict(seeds=float(np.mean(A['ctrl0'] & A['ctrl1'])), crossed=float(np.mean(A['graph0'] & A['ctrl1'])))
            R[rule] = rr
        res[sname] = R
    print(c, {s: {rl: (round(res[s][rl]['regret']['ctrl0'], 4), round(res[s][rl]['graph_minus_ctrl'], 4), round(res[s][rl]['seed_diff'], 4))
                  for rl in ('target', 'gain')} for s in ('all', 'window')}, flush=True)
    return res


def summary(out):
    done = [c for c in CORPORA if c in out]; S = {'corpora': done}
    for s in ('all', 'window'):
        for rl in ('target', 'gain'):
            g = [out[c][s][rl]['graph_minus_ctrl'] for c in done]; sd = [out[c][s][rl]['seed_diff'] for c in done]
            S[f'{s}|{rl}|graph_minus_ctrl'] = tint(g)
            S[f'{s}|{rl}|abs_seed_diff_rms'] = float(np.sqrt(np.mean(np.square(sd))))
            S[f'{s}|{rl}|seed_sd_rms'] = float(np.sqrt(np.mean(np.square(sd)) / 2))
            for nm in ('ctrl0', 'ctrl1', 'graph0'):
                S[f'{s}|{rl}|regret|{nm}'] = float(np.mean([out[c][s][rl]['regret'][nm] for c in done]))
            for k in ('seeds', 'crossed', 'shared'):
                S[f'{s}|{rl}|same|{k}'] = float(np.mean([out[c][s][rl]['same'][k] for c in done]))
            for d in DELTA[rl]:
                for nm in ('ctrl0', 'ctrl1', 'graph0'):
                    S[f'{s}|{rl}|acceptable_{d:g}|{nm}'] = float(np.mean([out[c][s][rl][f'acceptable_{d:g}'][nm] for c in done]))
                for k in ('seeds', 'crossed'):
                    S[f'{s}|{rl}|both_acceptable_{d:g}|{k}'] = float(np.mean([out[c][s][rl][f'both_acceptable_{d:g}'][k] for c in done]))
                S[f'{s}|{rl}|acceptable_set_share_{d:g}'] = float(np.mean([out[c][s][rl]['acceptable_set_share'][f'{d:g}'] for c in done]))
    return S


if __name__ == '__main__':
    path = f'{OUT}/pfa_sim.json'; out = json.load(open(path)) if os.path.exists(path) else {}
    for c in (sys.argv[1:] or CORPORA):
        out[c] = corpus(c); json.dump(out, open(path, 'w'), indent=1)
    out['_summary'] = summary(out); json.dump(out, open(path, 'w'), indent=1)
    print(json.dumps(out['_summary'], indent=1))
