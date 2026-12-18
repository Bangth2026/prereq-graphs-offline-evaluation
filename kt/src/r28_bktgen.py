"""Release 14.0.0: corpus-matched control with a LEARNING-MEDIATED generator (reviewer report on V2, M5.4).

Keeps every DBE-KT22 learner's real KC sequence (first 200 interactions) and draws the answers from the
prerequisite-gated BKT learner of the simulated world sim-DBE (r20_sim.py; parameters g, s, l, pi and the true graph A of
data/../graphs_r20/sim_dbe_world.npz, in the corpus's KC index): initial mastery drawn with prerequisite consistency,
learner speed a_u = exp(N(0, 0.5^2)), forgetting 0.002 per step for every mastered KC not practised, and

    practising an unmastered KC k masters it with probability  l_k a_u (RHO + (1 - RHO) f),
    f = share of the true prerequisites of k that are mastered   (form 'gated');   f = 1   (form 'free').

The answer to an attempt is correct with probability 1 - s_k if k is mastered, g_k otherwise. In 'gated' a missing
prerequisite slows LEARNING (the mechanism of the simulated worlds); in 'free' prerequisites play no role, so the pair is the
negative and positive control of the same generator on real sequences ('free' also draws the initial mastery without
prerequisite consistency). Both use the same random numbers.
Usage: python r28_bktgen.py   Outputs: data/dbe_kt22_bkt_{gated,free}.parquet, _true.json; results_r28/bktgen.json
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import MAXLEN
import r26_papfa as PA
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); DATA = f'{ROOT}/data'; OUT = f'{ROOT}/results_r28'; os.makedirs(OUT, exist_ok=True)
RHO = 0.05; FORGET = 0.002


def generate(Q, W, gated, seed=2828):
    n, T = Q.shape; K = len(W['g']); A = W['A'] > 0; pre = [np.flatnonzero(A[:, k]) for k in range(K)]
    rng = np.random.default_rng(seed); speed = np.exp(rng.normal(0, 0.5, n)); M = np.zeros((n, K), bool)
    draw = rng.random((n, K)) < W['pi']
    for k in W['order']:
        ok = np.ones(n, bool) if (len(pre[k]) == 0 or not gated) else (M[:, pre[k]].mean(1) >= 0.5)
        M[:, k] = draw[:, k] & ok
    Ua = rng.random((n, T)); Ul = rng.random((n, T)); Uf = rng.random((n, T, K)) < FORGET
    Y = np.zeros((n, T), int); idx = np.arange(n)
    for t in range(T):
        k = Q[:, t]; ok = k < K; kk = np.where(ok, k, 0); mk = M[idx, kk]
        y = np.where(mk, Ua[:, t] < 1 - W['s'][kk], Ua[:, t] < W['g'][kk]) & ok; Y[:, t] = y
        fr = Uf[:, t].copy(); fr[idx, kk] = False; fr[~ok] = False; M &= ~fr
        f = np.array([M[u, pre[c]].mean() if len(pre[c]) else 1.0 for u, c in zip(idx, kk)]) if gated else np.ones(n)
        pl = np.minimum(W['l'][kk] * speed * (RHO + (1 - RHO) * f), 1.0)
        learn = ok & ~mk & (Ul[:, t] < pl); M[idx[learn], kk[learn]] = True
    return Y


def main():
    W = dict(np.load(f'{ROOT}/graphs_r20/sim_dbe_world.npz'))
    raw = pd.read_parquet(f'{DATA}/dbe_kt22.parquet').groupby('user', sort=False).head(MAXLEN).reset_index(drop=True)
    K = len(W['g']); users = raw.user.unique().tolist(); names = raw.drop_duplicates('kc').set_index('kc').kc_name.to_dict()
    pos = raw.groupby('user', sort=False).cumcount().values; ui = pd.Series(range(len(users)), index=users)[raw.user].values
    Q = np.full((len(users), int(pos.max()) + 1), K); Q[ui, pos] = raw.kc.values
    out = {'real': PA.corpus_stats(raw, W['A'])}
    pairs = [[names[i], names[j]] for i, j in zip(*np.nonzero(W['A'] > 0))]
    for form in ('free', 'gated'):
        Y = generate(Q, W, form == 'gated'); m = Q < K; r_ = np.nonzero(m)
        df = pd.DataFrame({'user': np.array(users, dtype=object)[r_[0]], 'kc': Q[m], 'correct': Y[m], 'order': r_[1]})
        df['kc_name'] = df.kc.map(names); nm = f'dbe_kt22_bkt_{form}'
        df[['user', 'kc', 'kc_name', 'correct', 'order']].to_parquet(f'{DATA}/{nm}.parquet')
        json.dump({'pairs': pairs}, open(f'{DATA}/{nm}_true.json', 'w'))
        out[nm] = PA.corpus_stats(df, W['A']); print(nm, out[nm], flush=True)
    print('real', out['real']); json.dump(out, open(f'{OUT}/bktgen.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
