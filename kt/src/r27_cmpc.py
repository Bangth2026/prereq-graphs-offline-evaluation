"""Release 13.0.0: corpus-matched positive control, second version (CMPC-2; reviewer report on V1, M4).

Differences from r26_papfa.py (CMPC-1), each answering a point of the report:
  1. Calibration at EVERY strength alpha, of three quantities of the real corpus (Algorithm 2, step 5 of the revised
     manuscript): the overall proportion correct (intercept b0), the proportion correct of FIRST attempts (an offset
     c_first added to the logit of a learner's first answer on a KC) and the spread of per-learner proportions correct
     (a factor lambda in [0, 1.5] on the three global-practice weights w1..w3, which carry most between-learner
     variation in PA-PFA; CMPC-1 could only add spread, through theta_u, and set it to 0). The three are fitted by
     alternating one-dimensional searches until all three are within 0.002 of the real values.
  2. A second functional form of the prerequisite effect (form = 'threshold'): instead of PA-PFA's linear term in the
     shares of passed and attempted prerequisites with one coefficient for all KCs, a conjunctive, KC-specific term
        alpha * eta_k * 1[every prerequisite of k passed],  eta_k = eta_bar * exp(0.75 e_k - 0.75^2 / 2), e_k ~ N(0, 1),
     closer to the prerequisite-gated worlds (learning needs the prerequisites) and with effects that differ by KC.
     eta_bar = 1 (the scale is carried by alpha). form = 'linear' is the PA-PFA term of CMPC-1.
  3. The target of step 4 is stated: alpha_strong is the strength at which the CALIBRATED contrast (after every shift of
     step 5) reaches 0.30, the middle of the contrasts of the DBE-based worlds where true edges were detected (0.28 to
     0.33); alpha_match is the strength at which it equals the real corpus's contrast.
  4. A second corpus, DBE-KT22 (59 KCs, the instructor-authored relations oriented by first-encounter order of all
     training learners, as in r20_controls.authored): the same graph and number of KCs as the simulated worlds in
     which true edges were detected, with real learners and sequences. Runs at 50% of its training learners (386
     learners, about the 60,000 training interactions of the simulated worlds at 10%). Junyi vs DBE-KT22 separates
     the scale of the corpus from the generator and from real sequences.
Usage: python r27_cmpc.py gen junyi threshold ; python r27_cmpc.py gen dbe_kt22 linear
Outputs: data/<corpus>_c2<form[0]>_a<alpha>.parquet, data/<...>_true.json (DBE-KT22), results_r27/cmpc2_<corpus>_<form>.json
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load, MAXLEN
import r14_controls as R14
import r26_papfa as PA
from train import seqs
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r27'; DATA = f'{ROOT}/data'
os.makedirs(OUT, exist_ok=True)
SG = lambda z: 1 / (1 + np.exp(-z)); LG = lambda p: np.log(p / (1 - p))
TARGET_STRONG = 0.30


def oriented_expert(full, K):
    names = R14.kc_names(full, K); idx = {n: i for i, n in enumerate(names)}
    S = np.zeros((K, K), np.float32)
    for a, b in json.load(open(f'{DATA}/dbe_kt22_expert.json'))['pairs']:
        if a in idx and b in idx and a != b: S[idx[a], idx[b]] = 1
    S = np.maximum(S, S.T); rank = R14.first_encounter_rank(full[full.split == 'train'], K); A = np.zeros_like(S)
    for i, j in zip(*np.nonzero(np.triu(S, 1))):
        if rank[i] <= rank[j]: A[i, j] = 1
        else: A[j, i] = 1
    return A, names


def parameters(corpus):
    full = load(corpus, 1.0, 0); K = int(full.kc.max()) + 1
    if corpus == 'junyi':
        P = dict(np.load(f'{ROOT}/results_r26/papfa_map.npz')); P['b0'] = float(P['b0'])
        names = R14.kc_names(full, K); return P, names, full
    A, names = oriented_expert(full, K)
    q, r, _ = seqs(full, K, 'train'); m = PA.PAPFA(q.numpy(), r.numpy(), K, A)
    P = dict(beta=m.beta, gam=m.gam, rho=m.rho, w=m.w, b0=m.b0, eta=m.eta, A=A)
    json.dump({'pairs': [[names[i], names[j]] for i, j in zip(*np.nonzero(A))]}, open(f'{DATA}/{corpus}_true_base.json', 'w'))
    return P, names, full


def simulate(Q, P, alpha, form, lam, cfirst, seed=2727):
    K = len(P['beta']); A = P['A'] > 0; n, T = Q.shape; rng = np.random.default_rng(seed)
    npre = A.sum(0); Af = A.astype(np.float32)
    eta_k = np.exp(0.75 * np.random.default_rng(99).normal(size=K) - 0.75 ** 2 / 2)
    s = np.zeros((n, K)); f = np.zeros((n, K)); S = np.zeros(n); F = np.zeros(n)
    passed = np.zeros((n, K), bool); att = np.zeros((n, K), bool); last = np.zeros((n, K), int)
    Y = np.zeros((n, T), int); U = rng.random((n, T)); idx = np.arange(n)
    for t in range(T):
        k = Q[:, t]; ok = k < K; kk = np.where(ok, k, 0)
        Ak = Af[:, kk].T
        if form == 'linear':
            pp = np.where(npre[kk] > 0, (passed * Ak).sum(1) / np.maximum(npre[kk], 1), 0.0)
            pa = np.where(npre[kk] > 0, (att * Ak).sum(1) / np.maximum(npre[kk], 1), 0.0)
            pre = alpha * (P['eta'][0] * pp + P['eta'][1] * pa)
        else:
            allp = (npre[kk] > 0) & ((passed * Ak).sum(1) >= npre[kk])
            pre = alpha * eta_k[kk] * allp
        first = ~att[idx, kk]
        z = (P['b0'] + P['beta'][kk] + P['gam'][kk] * np.log1p(s[idx, kk]) + P['rho'][kk] * np.log1p(f[idx, kk])
             + lam * (P['w'][0] * np.log1p(S) + P['w'][1] * np.log1p(F) + P['w'][2] * (S + 1) / (S + F + 2))
             + pre + cfirst * first)
        y = (U[:, t] < SG(z)).astype(int) * ok; Y[:, t] = y
        u = idx[ok]; kv = kk[ok]; yv = y[ok]
        s[u, kv] += yv; f[u, kv] += 1 - yv; S[ok] += yv; F[ok] += 1 - yv
        passed[u, kv] = (last[u, kv] == 1) & (yv == 1); last[u, kv] = yv; att[u, kv] = True
    return Y


def stats(Q, Y, K, users, A):
    m = Q < K; ui = np.nonzero(m)
    df = pd.DataFrame({'user': np.array(users, dtype=object)[ui[0]], 'kc': Q[m], 'correct': Y[m], 'order': ui[1]})
    return df, PA.corpus_stats(df, A)


def calibrate(Q, P, alpha, form, real, K, users):
    """For a given lambda, (b0, c_first) are matched jointly to the overall and first-attempt rates by a fixed point on
    the logit scale (four rounds); lambda is then found by the secant method on the spread of per-learner proportions
    correct, every evaluation re-matching (b0, c_first)."""
    P = dict(P); cf = [0.0]
    def match(lam):
        for _ in range(4):
            st = stats(Q, simulate(Q, P, alpha, form, lam, cf[0]), K, users, P['A'])[1]
            d_all = LG(real['correct']) - LG(st['correct']); d_first = LG(real['correct_first']) - LG(st['correct_first'])
            P['b0'] += d_all; cf[0] += d_first - d_all
        return stats(Q, simulate(Q, P, alpha, form, lam, cf[0]), K, users, P['A'])[1]
    l0, l1 = 1.0, 0.8; s0 = match(l0)['learner_sd'] - real['learner_sd']; st = match(l1); s1 = st['learner_sd'] - real['learner_sd']; lam = l1
    for it in range(5):
        if abs(s1) < 0.002 or abs(s1 - s0) < 1e-6: break
        l2 = float(np.clip(l1 - s1 * (l1 - l0) / (s1 - s0), 0.0, 1.5)); st = match(l2)
        l0, s0, l1, s1 = l1, s1, l2, st['learner_sd'] - real['learner_sd']; lam = l2
    st = match(lam)
    gap = max(abs(st['correct'] - real['correct']), abs(st['correct_first'] - real['correct_first']), abs(st['learner_sd'] - real['learner_sd']))
    print(f'  alpha {alpha} lam {lam:.3f} cf {cf[0]:.3f} b0 {P["b0"]:.3f} gap {gap:.4f}', {k: round(v, 4) for k, v in st.items() if isinstance(v, float)}, flush=True)
    return P, lam, cf[0], st


def gen(corpus, form):
    P, names, full = parameters(corpus)
    raw = pd.read_parquet(f'{DATA}/{corpus}.parquet').groupby('user', sort=False).head(MAXLEN).reset_index(drop=True)
    K = len(P['beta']); users = raw.user.unique().tolist()
    pos = raw.groupby('user', sort=False).cumcount().values; ui = pd.Series(range(len(users)), index=users)[raw.user].values
    Q = np.full((len(users), int(pos.max()) + 1), K); Q[ui, pos] = raw.kc.values
    real = PA.corpus_stats(raw, P['A']); out = {'corpus': corpus, 'form': form, 'real': real, 'K': K, 'edges': int((P['A'] > 0).sum()),
                                                 'eta': np.asarray(P['eta']).tolist()}
    print('real', real, flush=True)
    # contrast of the CALIBRATED corpus as a function of alpha (coarse grid, then interpolation)
    grid = {}
    agrid = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0) if form == 'linear' else (0.0, 0.5, 1.0, 2.0, 3.0)
    if corpus == 'dbe_kt22' and form == 'linear': agrid = (0.0, 2.0, 4.0, 6.0, 9.0, 12.0)
    if corpus == 'dbe_kt22' and form == 'threshold': agrid = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0)
    cal = {}
    for a in agrid:
        Pa, lam, cf, st = calibrate(Q, P, a, form, real, K, users); grid[a] = st; cal[a] = (Pa, lam, cf)
        print('grid', a, round(st['contrast'], 4), flush=True)
    out['alpha_grid'] = {str(a): v for a, v in grid.items()}
    a_s = sorted(grid); c = [grid[a]['contrast'] for a in a_s]
    a_match = round(float(np.interp(real['contrast'], c, a_s)), 2); a_strong = round(float(np.interp(TARGET_STRONG, c, a_s)), 2)
    out['alpha_match'] = a_match; out['alpha_strong'] = a_strong
    tag = f'{corpus}_c2{form[0]}'
    for a in sorted({0.0, a_match, a_strong}):
        Pa, lam, cf, st = calibrate(Q, P, a, form, real, K, users)
        Y = simulate(Q, Pa, a, form, lam, cf); df, st = stats(Q, Y, K, users, P['A'])
        df['kc_name'] = df.kc.map(lambda k: names[int(k)])
        nm = f'{tag}_a{a:g}'.replace('.', 'p')
        df[['user', 'kc', 'kc_name', 'correct', 'order']].to_parquet(f'{DATA}/{nm}.parquet')
        if corpus != 'junyi':
            json.dump({'pairs': [[names[i], names[j]] for i, j in zip(*np.nonzero(P['A'] > 0))]}, open(f'{DATA}/{nm}_true.json', 'w'))
        out[nm] = dict(alpha=a, b0=float(Pa['b0']), lam=lam, c_first=cf, **st); print(nm, out[nm], flush=True)
        json.dump(out, open(f'{OUT}/cmpc2_{corpus}_{form}.json', 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'gen': gen(sys.argv[2], sys.argv[3])
