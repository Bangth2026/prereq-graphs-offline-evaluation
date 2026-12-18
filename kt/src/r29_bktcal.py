"""Release 15.0.0 (reviewer report on V3, N4): CALIBRATED learning-mediated corpus-matched controls on real DBE-KT22 sequences.

As r28_bktgen.py (the prerequisite-gated BKT learner of sim-DBE drawn along the real KC sequences), with three forms that
separate the mechanism from the initial state:
  free       prerequisites play no role: initial mastery drawn independently of the graph, learning not slowed;
  learnonly  learning slowed by unmastered prerequisites (l_k a_u (RHO + (1 - RHO) f)); initial mastery independent of
             the graph, so any prerequisite-answer association must come from learning;
  gated      as learnonly, and initial mastery consistent with the graph (the r28 'gated' form).
Each form is calibrated, as Algorithm 2 does for PA-PFA, to the real corpus's overall proportion correct, first-attempt
proportion correct and spread of per-learner proportions correct: the probability of a correct answer is
sigmoid(logit(p_BKT) + b0 + c_first * [first attempt]), and the learner speed is a_u = exp(N(0, 0.5^2)) as in sim-DBE, and a learner ability theta_u ~ N(0, lam^2) is added to the logit
(speed alone cannot produce the real spread). (b0, c_first) are fitted by a fixed point on the logit scale for each lam,
and lam by a grid then secant on the spread. Common random
numbers across forms.
Usage: python r29_bktcal.py   Outputs: data/dbe_kt22_bkc_{free,learnonly,gated}.parquet, _true.json; results_r29/bktcal.json
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import MAXLEN
import r26_papfa as PA
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); DATA = f'{ROOT}/data'; OUT = f'{ROOT}/results_r29'; os.makedirs(OUT, exist_ok=True)
RHO = 0.05; FORGET = 0.002; SG = lambda z: 1 / (1 + np.exp(-z)); LG = lambda p: np.log(p / (1 - p))


def generate(Q, W, form, b0, cf, lam, seed=2929):
    n, T = Q.shape; K = len(W['g']); A = W['A'] > 0; pre = [np.flatnonzero(A[:, k]) for k in range(K)]
    rng = np.random.default_rng(seed); z = rng.normal(0, 1, n); speed = np.exp(0.5 * z); theta = lam * rng.normal(0, 1, n); M = np.zeros((n, K), bool)
    draw = rng.random((n, K)) < W['pi']
    for k in W['order']:
        ok = np.ones(n, bool) if (len(pre[k]) == 0 or form != 'gated') else (M[:, pre[k]].mean(1) >= 0.5)
        M[:, k] = draw[:, k] & ok
    Ua = rng.random((n, T)); Ul = rng.random((n, T)); Uf = rng.random((n, T, K)) < FORGET
    Y = np.zeros((n, T), int); idx = np.arange(n); att = np.zeros((n, K), bool)
    for t in range(T):
        k = Q[:, t]; ok = k < K; kk = np.where(ok, k, 0); mk = M[idx, kk]; first = ~att[idx, kk]
        pb = np.where(mk, 1 - W['s'][kk], W['g'][kk]); p = SG(LG(pb) + b0 + cf * first + theta)
        y = (Ua[:, t] < p) & ok; Y[:, t] = y; att[idx[ok], kk[ok]] = True
        fr = Uf[:, t].copy(); fr[idx, kk] = False; fr[~ok] = False; M &= ~fr
        f = np.array([M[u, pre[c]].mean() if len(pre[c]) else 1.0 for u, c in zip(idx, kk)]) if form != 'free' else np.ones(n)
        pl = np.minimum(W['l'][kk] * speed * (RHO + (1 - RHO) * f), 1.0)
        learn = ok & ~mk & (Ul[:, t] < pl); M[idx[learn], kk[learn]] = True
    return Y


def stats(Q, Y, K, users, A):
    m = Q < K; r_ = np.nonzero(m)
    df = pd.DataFrame({'user': np.array(users, dtype=object)[r_[0]], 'kc': Q[m], 'correct': Y[m], 'order': r_[1]})
    return df, PA.corpus_stats(df, A)


def calibrate(Q, W, form, real, K, users):
    st_ = {}
    def match(lam):
        b0, cf = 0.0, 0.0
        for _ in range(4):
            st = stats(Q, generate(Q, W, form, b0, cf, lam), K, users, W['A'])[1]
            da = LG(real['correct']) - LG(st['correct']); dfst = LG(real['correct_first']) - LG(st['correct_first'])
            b0 += da; cf += dfst - da
        st = stats(Q, generate(Q, W, form, b0, cf, lam), K, users, W['A'])[1]; st_[lam] = (b0, cf, st); return st
    grid = [0.0, 0.4, 0.8, 1.2]; sds = {l: match(l)['learner_sd'] for l in grid}
    best = min(grid, key=lambda l: abs(sds[l] - real['learner_sd']))
    l0 = best; l1 = best + (0.2 if sds[best] < real['learner_sd'] else -0.2); l1 = max(l1, 0.0)
    s0 = sds[l0] - real['learner_sd']; s1 = match(l1)['learner_sd'] - real['learner_sd']
    for _ in range(4):
        if abs(s1) < 0.002 or abs(s1 - s0) < 1e-6: break
        l2 = float(np.clip(l1 - s1 * (l1 - l0) / (s1 - s0), 0.0, 3.0)); l0, s0, l1 = l1, s1, l2; s1 = match(l2)['learner_sd'] - real['learner_sd']
    lam = l1 if abs(s1) <= abs(s0) else l0; b0, cf, st = st_[lam]
    return b0, cf, lam, st


def main():
    W = dict(np.load(f'{ROOT}/graphs_r20/sim_dbe_world.npz'))
    raw = pd.read_parquet(f'{DATA}/dbe_kt22.parquet').groupby('user', sort=False).head(MAXLEN).reset_index(drop=True)
    K = len(W['g']); users = raw.user.unique().tolist(); names = raw.drop_duplicates('kc').set_index('kc').kc_name.to_dict()
    pos = raw.groupby('user', sort=False).cumcount().values; ui = pd.Series(range(len(users)), index=users)[raw.user].values
    Q = np.full((len(users), int(pos.max()) + 1), K); Q[ui, pos] = raw.kc.values
    real = PA.corpus_stats(raw, W['A']); out = {'real': real}
    pairs = [[names[i], names[j]] for i, j in zip(*np.nonzero(W['A'] > 0))]
    for form in ('free', 'learnonly', 'gated'):
        b0, cf, lam, st = calibrate(Q, W, form, real, K, users)
        Y = generate(Q, W, form, b0, cf, lam); df, st = stats(Q, Y, K, users, W['A']); df['kc_name'] = df.kc.map(names)
        nm = f'dbe_kt22_bkc_{form}'; df[['user', 'kc', 'kc_name', 'correct', 'order']].to_parquet(f'{DATA}/{nm}.parquet')
        json.dump({'pairs': pairs}, open(f'{DATA}/{nm}_true.json', 'w'))
        out[nm] = dict(b0=float(b0), c_first=float(cf), lam=float(lam), **st); print(nm, out[nm], flush=True)
        json.dump(out, open(f'{OUT}/bktcal.json', 'w'), indent=1)
    print('real', real)


if __name__ == '__main__':
    main()
