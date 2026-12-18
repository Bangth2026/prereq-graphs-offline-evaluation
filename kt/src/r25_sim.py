"""Release 11.0.0: two further simulated worlds for the positive control (reviewer report on V7, M1(b), M1(c), question 1).

sim_rndloc_mix  a random prerequisite graph matched to the curriculum distances of G*: the parameters and perturbed
                curriculum walk of sim_dbe_mix, but for every edge i -> j of the DBE-KT22 graph G* (curriculum positions
                p_i < p_j, distance p_j - p_i) a random pair a -> b with the same distance p_b - p_a is drawn (seed 2525),
                excluding the pairs of G* in either direction and pairs drawn before. It has the 50 edges and the
                distance profile of G*, so prerequisites sit as close to their KCs in the curriculum as in sim_dbe_mix,
                and none of its edges is an edge of G*. RHO = 0.05. (Question 1: does the edge term rise when the random
                graph joins KCs close in curriculum order?)
sim_pfa_mix     a different learning model on the graph G* of sim_dbe_mix (M1(c)): a graded, logistic learner in the
                spirit of PFA instead of the all-or-none BKT gate. Learner u has a skill x_uk >= 0 on every KC and an
                ability theta_u ~ N(0, 0.5^2);
                    P(correct on k) = g_k + (1 - s_k - g_k) * sigmoid(8 (x_uk - 0.5) + theta_u);
                practising k raises x_uk by l_k a_u (RHO + (1 - RHO) f_uk) (1 + 0.5 y), with f_uk the mean of
                min(1, x_uj) over the true prerequisites j of k (f = 1 without prerequisites), RHO = 0.05, y the answer
                (success counts more than failure, as in PFA); every unpractised skill decays by the factor 0.998 per
                step. x starts at 1 where the initial mastery draw of sim_dbe says mastered, else 0. A KC is counted as
                mastered when x_uk >= 1. Same KCs, g, s, l, pi, learner speed, curriculum walk (perturbed, SD K/3) and
                random streams as sim_dbe_mix.
Logs: 3,000 learners x 200 steps (seed 4242), as for the other worlds.
Usage: python r25_sim.py world ; python r25_sim.py share   (results_r25/prereq_share_r25.json)
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r20_sim as S
import r22_sim as M
DATA = S.DATA; OUT = f'{S.ROOT}/results_r25'; os.makedirs(OUT, exist_ok=True)
WORLDS = ('sim_rndloc_mix', 'sim_pfa_mix')
RHO = 0.05; DECAY = 0.998; SLOPE = 8.0


def matched_graph(W, seed=2525):
    A0 = W['A'] > 0; K = W['K']; pos = np.empty(K, int); pos[W['order']] = np.arange(K)
    rng = np.random.default_rng(seed); A = np.zeros((K, K), np.float32); byp = W['order']
    for i, j in sorted(zip(*np.nonzero(A0))):
        dist = pos[j] - pos[i]
        cand = [(byp[p], byp[p + dist]) for p in range(K - dist)]
        cand = [(a, b) for a, b in cand if not (A0[a, b] or A0[b, a] or A[a, b] or A[b, a])]
        a, b = cand[rng.integers(len(cand))]; A[a, b] = 1
    return A


class PFALearners(M.MixLearners):
    def __init__(s, W, n, seed, sd):
        super().__init__(W, n, seed, sd)
        s.x = s.m.astype(float)
        ss = np.random.SeedSequence(seed + 2)
        s.theta = np.array([np.random.default_rng(k).normal(0, 0.5) for k in ss.spawn(n)])

    def p_true(s):
        W = s.W; z = 1 / (1 + np.exp(-(SLOPE * (s.x - 0.5) + s.theta[:, None])))
        return W['g'] + (1 - W['s'] - W['g']) * z

    def step(s, ch, walk=False):
        W = s.W; y = np.zeros(s.n, int); P = s.p_true()
        for u in range(s.n):
            k = ch[u]; xu = s.x[u]
            y[u] = int(s.r_ans[u].random() < P[u, k])
            s.r_forget[u].random(W['K'])                                       # keep the streams aligned with BKT worlds
            pre = s.pre[k]; f = np.minimum(1.0, xu[pre]).mean() if len(pre) else 1.0
            keep = xu[k]; xu *= DECAY; xu[k] = keep
            xu[k] += W['l'][k] * s.speed[u] * (RHO + (1 - RHO) * f) * (1 + 0.5 * y[u])
            s.r_learn[u].random()
            s.m[u] = xu >= 1.0
            if walk:
                cur = s.lorder[u][min(s.ptr[u], W['K'] - 1)]
                if k == cur:
                    s.att[u] += 1; s.streak[u] = s.streak[u] + 1 if y[u] else 0
                    if s.streak[u] >= 3 or s.att[u] >= 6: s.ptr[u] += 1; s.att[u] = 0; s.streak[u] = 0
        return y


def world(name):
    W = S.load_world('sim_dbe')
    if name == 'sim_rndloc_mix': W['A'] = matched_graph(W)
    np.savez_compressed(f'{DATA}/{name}_world.npz', **{k: W[k] for k in ('A', 'g', 's', 'l', 'pi', 'order', 'rank')}, rho=RHO)
    names = W['names']
    json.dump({'note': f'true prerequisite graph of {name} (r25_sim.py)', 'pairs': [(names[i], names[j]) for i, j in zip(*np.nonzero(W['A']))]},
              open(f'{DATA}/{name}_true.json', 'w'))
    return W


def learners(name, W, n, seed):
    if name == 'sim_pfa_mix': return PFALearners(W, n, seed, W['K'] / 3)
    return M.MixLearners(W, n, seed, W['K'] / 3)


def gen(name):
    W = world(name); L = learners(name, W, S.N_LOG, 4242)
    Q = np.zeros((S.N_LOG, S.T_LOG), int); Y = np.zeros((S.N_LOG, S.T_LOG), int)
    for t_ in range(S.T_LOG):
        ch = L.walk_choice(); Q[:, t_] = ch; Y[:, t_] = L.step(ch, walk=True)
    names = W['names']
    df = pd.DataFrame({'user': np.repeat([f'u{u:05d}' for u in range(S.N_LOG)], S.T_LOG), 'kc': Q.ravel(),
                       'kc_name': [names[k] for k in Q.ravel()], 'correct': Y.ravel(), 'order': np.tile(np.arange(S.T_LOG), S.N_LOG)})
    df.to_parquet(f'{DATA}/{name}.parquet')
    G0 = S.load_world('sim_dbe')['A'] > 0
    print(name, 'edges', int((W['A'] > 0).sum()), 'shared with G*', int(((W['A'] > 0) & G0).sum()), 'correct', round(df.correct.mean(), 3),
          'mastered at end', round(float(L.m.mean()), 3), flush=True)


def share(name):
    W = S.load_world(name); L = learners(name, W, S.N_LOG, 4242)
    seen = np.zeros((S.N_LOG, W['K']), bool); A = W['A'] > 0; npre = A.sum(0)
    tot = 0; before = 0; fc = {True: [], False: []}
    for t_ in range(S.T_LOG):
        ch = L.walk_choice(); idx = np.arange(S.N_LOG); fa = ~seen[idx, ch]
        unmet = np.array([(A[:, k] & ~L.m[u]).any() for u, k in zip(idx, ch)])
        y = L.step(ch, walk=True); tot += fa.sum(); before += (fa & unmet).sum()
        for f, u_, yy in zip(fa & (npre[ch] > 0), unmet, y):
            if f: fc[bool(u_)].append(yy)
        seen[idx, ch] = True
    return dict(share_all=float(before / tot), correct_if_unmet=float(np.mean(fc[True])), correct_if_met=float(np.mean(fc[False])),
                contrast=float(np.mean(fc[False]) - np.mean(fc[True])))


if __name__ == '__main__':
    if sys.argv[1] == 'world':
        for n in WORLDS: gen(n)
    else:
        out = {n: share(n) for n in WORLDS}; json.dump(out, open(f'{OUT}/prereq_share_r25.json', 'w'), indent=1); print(out)
