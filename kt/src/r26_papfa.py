"""Release 12.0.0: prerequisite-aware PFA (PA-PFA) and the corpus-matched positive control (reviewer report on V8,
M1(a) and M6).

PA-PFA. The causal PFA of r25_pfa_sim.py plus two terms for the learner's state on the prerequisites of the target KC
in a graph A (prerequisite j -> KC k):
    logit P(correct on k) = b0 + beta_k + gamma_k log(1 + s_k) + rho_k log(1 + f_k)
                            + w1 log(1 + S) + w2 log(1 + F) + w3 (S + 1) / (S + F + 2)
                            + eta_pass * pi_pass(k) + eta_att * pi_att(k),
  pi_pass(k): share of the prerequisites of k whose last two answers were both correct (the passed criterion of the
              gate, Section 4.5); pi_att(k): share of the prerequisites of k attempted at least once. Both are 0 for a
              KC without prerequisites (a constant per KC, absorbed by beta_k).
  Fitted by L2-penalised logistic regression (C = 1) on every interaction of the training learners of split 1, with the
  counts of earlier interactions only (causal). Graphs: the Junyi map, its degree-preserving rewiring (seed 1000), the
  support graph of all training learners (G100) and its rewiring, and no graph (eta terms absent). Held-out fit: mean
  log-likelihood per interaction on the test learners, all interactions and first attempts.

Corpus-matched positive control (Algorithm 2 of the manuscript). Keep every learner's real KC sequence (6,000 learners,
first 200 interactions) and replace the answers by draws from PA-PFA fitted with the map, with the prerequisite
coefficients scaled by alpha:
    alpha = 0       answers do not depend on prerequisites (negative control: no edge can help);
    alpha = 1       the prerequisite dependence fitted on Junyi;
    alpha = a_DBE   the scale at which the out-of-order contrast (proportion correct of first attempts with every map
                    prerequisite passed minus with some prerequisite not passed) reaches 0.30, the contrast of the
                    DBE-based worlds where true edges were detected (Table S26.4b of V8).
The answers are drawn sequentially (the counts and prerequisite states follow the simulated answers), with learner
ability added as theta_u ~ N(0, sd_theta^2), sd_theta chosen so that the spread of per-learner proportions correct
matches the real corpus. Every corpus statistic is reported for the real and generated logs.
Usage: python r26_papfa.py fit ; python r26_papfa.py gen ; python r26_papfa.py stats
Outputs: results_r26/papfa_fit.json, data/junyi_cmpc_a<alpha>.parquet, results_r26/cmpc_corpora.json
"""
import os, sys, json, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load, transition_support, rewire, MAXLEN
import r14_controls as R14
from train import seqs
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r26'; DATA = f'{ROOT}/data'
os.makedirs(OUT, exist_ok=True)
SG = lambda z: 1 / (1 + np.exp(-z))


def graphs(name='junyi'):
    full = load(name, 1.0, 0); K = int(full.kc.max()) + 1; names = R14.kc_names(full, K)
    Amap = R14.junyi_map(names); np.fill_diagonal(Amap, 0)
    tr = full[full.split == 'train']; G100 = (transition_support(tr, K) > 0).astype(np.float32)
    return full, K, {'map': Amap, 'map_dp': rewire(Amap, seed=1000)[0].astype(np.float32),
                     'g100': G100, 'g100_dp': rewire(G100, seed=1000)[0].astype(np.float32)}


def features(q, r, K, A):
    """Rows per interaction: k, s_k, f_k, S, F, pi_pass, pi_att, first, y (causal)."""
    pre = [np.flatnonzero(A[:, k]) for k in range(K)] if A is not None else [np.array([], int)] * K
    rows = []
    for i in range(q.shape[0]):
        s = np.zeros(K); f = np.zeros(K); S = F = 0; last2 = np.zeros((K, 2), int); att = np.zeros(K, bool)
        for t in range(q.shape[1]):
            k = q[i, t]
            if k >= K: break
            y = r[i, t]; p = pre[k]
            pp = float((last2[p].sum(1) == 2).mean()) if len(p) else 0.0
            pa = float(att[p].mean()) if len(p) else 0.0
            rows.append((k, s[k], f[k], S, F, pp, pa, float(not att[k]), y))
            if y: s[k] += 1; S += 1
            else: f[k] += 1; F += 1
            last2[k] = (last2[k, 1], y); att[k] = True
    return np.array(rows, float)


def design(X, K, with_pre):
    n = len(X); k = X[:, 0].astype(int); ls = np.log1p(X[:, 1]); lf = np.log1p(X[:, 2]); S, F = X[:, 3], X[:, 4]
    rows = np.repeat(np.arange(n), 3); cols = np.stack([k, K + k, 2 * K + k], 1).ravel(); vals = np.stack([np.ones(n), ls, lf], 1).ravel()
    M = sp.csr_matrix((vals, (rows, cols)), shape=(n, 3 * K))
    g = [np.log1p(S), np.log1p(F), (S + 1) / (S + F + 2)] + ([X[:, 5], X[:, 6]] if with_pre else [])
    return sp.hstack([M, sp.csr_matrix(np.stack(g, 1))]).tocsr()


class PAPFA:
    def __init__(s, q, r, K, A):
        s.K = K; s.A = A; X = features(q, r, K, A); s.wp = A is not None
        s.m = LogisticRegression(C=1.0, max_iter=3000).fit(design(X, K, s.wp), X[:, 8].astype(int))
        w = s.m.coef_[0]; s.b0 = float(s.m.intercept_[0])
        s.beta, s.gam, s.rho = w[:K], w[K:2 * K], w[2 * K:3 * K]; s.w = w[3 * K:3 * K + 3]
        s.eta = w[3 * K + 3:3 * K + 5] if s.wp else np.zeros(2); s.n_rows = len(X)

    def loglik(s, q, r):
        X = features(q, r, s.K, s.A); p = s.m.predict_proba(design(X, s.K, s.wp))[:, 1]; y = X[:, 8]
        ll = y * np.log(p) + (1 - y) * np.log(1 - p); fa = X[:, 7] > 0
        from sklearn.metrics import roc_auc_score
        return dict(ll=float(ll.mean()), ll_first=float(ll[fa].mean()), auc=float(roc_auc_score(y, p)),
                    auc_first=float(roc_auc_score(y[fa], p[fa])), n=int(len(y)), n_first=int(fa.sum()))


def fit():
    full, K, G = graphs(); tq, tr_, _ = seqs(full, K, 'train'); sq, sr, _ = seqs(full, K, 'test')
    tq, tr_, sq, sr = tq.numpy(), tr_.numpy(), sq.numpy(), sr.numpy()
    out = {'K': K, 'edges': {g: int(A.sum()) for g, A in G.items()}}
    for g in ('none', 'map', 'map_dp', 'g100', 'g100_dp'):
        A = None if g == 'none' else G[g]; m = PAPFA(tq, tr_, K, A)
        out[g] = dict(eta_pass=float(m.eta[0]), eta_att=float(m.eta[1]), w=m.w.tolist(), b0=m.b0, rows=m.n_rows, test=m.loglik(sq, sr))
        print(g, out[g], flush=True)
        if g == 'map':
            np.savez_compressed(f'{OUT}/papfa_map.npz', beta=m.beta, gam=m.gam, rho=m.rho, w=m.w, b0=m.b0, eta=m.eta, A=G['map'])
    json.dump(out, open(f'{OUT}/papfa_fit.json', 'w'), indent=1)


# ---------------------------------------------------------------- generation along real KC sequences
def simulate(Q, P, alpha, sd_theta, seed=2626):
    """Q: [n, T] KC sequences (padding K). P: fitted PA-PFA parameters. Returns answers [n, T]."""
    K = len(P['beta']); A = P['A'] > 0; n, T = Q.shape; rng = np.random.default_rng(seed)
    npre = A.sum(0); theta = rng.normal(0, sd_theta, n)
    s = np.zeros((n, K)); f = np.zeros((n, K)); S = np.zeros(n); F = np.zeros(n)
    passed = np.zeros((n, K), bool); att = np.zeros((n, K), bool); last = np.zeros((n, K), int)
    Af = A.astype(np.float32); Y = np.zeros((n, T), int); U = rng.random((n, T))
    for t in range(T):
        k = Q[:, t]; ok = k < K; kk = np.where(ok, k, 0); idx = np.arange(n)
        Ak = Af[:, kk].T                                                   # [n, K] prerequisites of each learner's KC
        pp = np.where(npre[kk] > 0, (passed * Ak).sum(1) / np.maximum(npre[kk], 1), 0.0)
        pa = np.where(npre[kk] > 0, (att * Ak).sum(1) / np.maximum(npre[kk], 1), 0.0)
        z = (P['b0'] + P['beta'][kk] + P['gam'][kk] * np.log1p(s[idx, kk]) + P['rho'][kk] * np.log1p(f[idx, kk])
             + P['w'][0] * np.log1p(S) + P['w'][1] * np.log1p(F) + P['w'][2] * (S + 1) / (S + F + 2)
             + alpha * (P['eta'][0] * pp + P['eta'][1] * pa) + theta)
        y = (U[:, t] < SG(z)).astype(int) * ok; Y[:, t] = y
        u = idx[ok]; kv = kk[ok]; yv = y[ok]
        s[u, kv] += yv; f[u, kv] += 1 - yv; S[ok] += yv; F[ok] += 1 - yv
        passed[u, kv] = (last[u, kv] == 1) & (yv == 1); last[u, kv] = yv; att[u, kv] = True
    return Y


def order_stats(df, A):
    """Out-of-order first attempts with the passed criterion (r23_order.py): share of first attempts at a KC with
    prerequisites whose prerequisites are not all passed, and the proportion correct with all passed / not."""
    A = A > 0; K = A.shape[0]; npre = A.sum(0); unmet_y = []; met_y = []
    for _, g in df.groupby('user', sort=False):
        last = np.zeros((K, 2), int); att = np.zeros(K, bool)
        for k, y in zip(g.kc.values, g.correct.values):
            if not att[k] and npre[k] > 0:
                p = np.flatnonzero(A[:, k]); (met_y if (last[p].sum(1) == 2).all() else unmet_y).append(y)
            last[k] = (last[k, 1], y); att[k] = True
    return dict(share_unmet=len(unmet_y) / max(1, len(unmet_y) + len(met_y)), correct_unmet=float(np.mean(unmet_y)),
                correct_met=float(np.mean(met_y)), contrast=float(np.mean(met_y) - np.mean(unmet_y)), n=len(unmet_y) + len(met_y))


def corpus_stats(df, A):
    d = df.groupby('user', sort=False).head(MAXLEN)
    first = ~d.duplicated(['user', 'kc'])
    pl = d.groupby('user').correct.mean()
    return dict(correct=float(d.correct.mean()), correct_first=float(d.correct[first].mean()), learner_sd=float(pl.std()),
                **order_stats(d, A))


def _frame(full_raw, Q, Y, users):
    rows = []
    for i, u in enumerate(users):
        n = int((Q[i] < 10 ** 9).sum())
        rows.append(pd.DataFrame({'user': u, 'kc': Q[i, :n], 'correct': Y[i, :n], 'order': np.arange(n)}))
    return pd.concat(rows, ignore_index=True)


def gen():
    P = dict(np.load(f'{OUT}/papfa_map.npz')); P['b0'] = float(P['b0'])
    raw = pd.read_parquet(f'{DATA}/junyi.parquet').groupby('user', sort=False).head(MAXLEN).reset_index(drop=True)
    K = len(P['beta']); names = raw.drop_duplicates('kc').set_index('kc').kc_name.to_dict()
    users = raw.user.unique().tolist(); L = raw.groupby('user', sort=False).size().reindex(users).values
    T = int(L.max()); Q = np.full((len(users), T), K)
    pos = raw.groupby('user', sort=False).cumcount().values; ui = pd.Series(range(len(users)), index=users)[raw.user].values
    Q[ui, pos] = raw.kc.values
    real = corpus_stats(raw, P['A']); out = {'real': real}
    print('real', real, flush=True)
    # learner spread: choose sd_theta on a grid so that the per-learner SD of proportion correct matches (alpha = 1)
    best = None
    for sd in (0.0, 0.3, 0.5, 0.7, 0.9, 1.1):
        Y = simulate(Q, P, 1.0, sd); d = pd.DataFrame({'user': np.repeat(users, T), 'v': Y.ravel(), 'k': Q.ravel()})
        d = d[d.k < K]; lsd = float(d.groupby('user').v.mean().std())
        print('sd_theta', sd, 'learner_sd', round(lsd, 4), flush=True)
        if best is None or abs(lsd - real['learner_sd']) < best[1]: best = (sd, abs(lsd - real['learner_sd']))
    sd = best[0]; out['sd_theta'] = sd
    # alpha at which the generated out-of-order contrast equals the real one (linear interpolation on a grid)
    grid = {}
    for a in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0):
        Y = simulate(Q, P, a, sd); st = order_stats(frame(raw, Q, Y, users, K), P['A']); grid[a] = st
        print('alpha', a, st, flush=True)
    out['alpha_grid'] = {str(a): v for a, v in grid.items()}
    a_s = sorted(grid); c = [grid[a]['contrast'] for a in a_s]
    a_match = float(np.interp(real['contrast'], c, a_s)); a_match = round(a_match, 2); out['alpha_match'] = a_match
    for a in (0.0, a_match, 6.0):
        Pa = dict(P)
        for _ in range(3):                                              # keep the overall proportion correct of the corpus
            Y = simulate(Q, Pa, a, sd); cr = Y[Q < K].mean()
            Pa['b0'] = Pa['b0'] + np.log(real['correct'] / (1 - real['correct'])) - np.log(cr / (1 - cr))
        Y = simulate(Q, Pa, a, sd); df = frame(raw, Q, Y, users, K); df['kc_name'] = df.kc.map(names)
        nm = f'junyi_cmpc_a{a:g}'.replace('.', 'p')
        df[['user', 'kc', 'kc_name', 'correct', 'order']].to_parquet(f'{DATA}/{nm}.parquet')
        out[nm] = dict(alpha=a, b0=float(Pa['b0']), **corpus_stats(df, P['A'])); print(nm, out[nm], flush=True)
    json.dump(out, open(f'{OUT}/cmpc_corpora.json', 'w'), indent=1)


def frame(raw, Q, Y, users, K):
    m = Q < K; ui = np.nonzero(m)
    return pd.DataFrame({'user': np.array(users, dtype=object)[ui[0]], 'kc': Q[m], 'correct': Y[m], 'order': ui[1]})


if __name__ == '__main__':
    {'fit': fit, 'gen': gen}[sys.argv[1]]()
