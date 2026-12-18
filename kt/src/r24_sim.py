"""Release 10.0.0: two further simulated worlds for the positive control (reviewer comment M3, question 5).

sim_dbe_mix_soft  the world of sim_dbe_mix (parameters, true graph, perturbed curriculum walk) with a softer prerequisite
                  gate: an unmastered KC is learned with probability l_k a_u (RHO + (1 - RHO) f) with RHO = 0.3 instead
                  of 0.05, so a KC whose prerequisites are unmastered is harder, not nearly impossible, to learn.
sim_rnd_mix       an independent prerequisite graph: the KCs, guess, slip, learning rates and initial mastery draws of
                  sim_dbe, but a random DAG with as many edges as the DBE-KT22 graph (50 on 59 KCs), drawn uniformly
                  over the pairs of KCs (seed 2424) and directed from the KC met earlier in the curriculum to the one met
                  later; curriculum walk perturbed as in sim_dbe_mix (SD K/3), RHO = 0.05. It shares no edge
                  constraint with sim_dbe and was not built from transitions.
Logs: 3,000 learners x 200 steps (seed 4242), as for the other worlds. The share of first attempts made before every true
prerequisite is mastered is recorded as in r22_sim.share.
Usage: python r24_sim.py world ; python r24_sim.py share   (results_r24/prereq_share_r24.json)
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r20_sim as S
import r22_sim as M
DATA = S.DATA; OUT = f'{S.ROOT}/results_r24'; os.makedirs(OUT, exist_ok=True)
WORLDS = {'sim_dbe_mix_soft': dict(base='sim_dbe', rho=0.3, graph='same'),
          'sim_rnd_mix': dict(base='sim_dbe', rho=0.05, graph='random')}


def world(name):
    cfg = WORLDS[name]; W = S.load_world(cfg['base']); K = W['K']
    if cfg['graph'] == 'random':
        rng = np.random.default_rng(2424); n = int((W['A'] > 0).sum()); A = np.zeros((K, K), np.float32)
        iu, ju = np.triu_indices(K, 1)
        for e in rng.choice(len(iu), n, replace=False):
            i, j = iu[e], ju[e]
            if (W['rank'][i], i) <= (W['rank'][j], j): A[i, j] = 1
            else: A[j, i] = 1
        W['A'] = A
    np.savez_compressed(f'{DATA}/{name}_world.npz', **{k: W[k] for k in ('A', 'g', 's', 'l', 'pi', 'order', 'rank')}, rho=cfg['rho'])
    names = W['names']
    json.dump({'note': f'true prerequisite graph of {name} (r24_sim.py)', 'pairs': [(names[i], names[j]) for i, j in zip(*np.nonzero(W['A']))]},
              open(f'{DATA}/{name}_true.json', 'w'))
    return W


def gen(name):
    cfg = WORLDS[name]; W = world(name); S.RHO = cfg['rho']
    L = M.MixLearners(W, S.N_LOG, 4242, W['K'] / 3)
    Q = np.zeros((S.N_LOG, S.T_LOG), int); Y = np.zeros((S.N_LOG, S.T_LOG), int)
    for t_ in range(S.T_LOG):
        ch = L.walk_choice(); Q[:, t_] = ch; Y[:, t_] = L.step(ch, walk=True)
    names = W['names']
    df = pd.DataFrame({'user': np.repeat([f'u{u:05d}' for u in range(S.N_LOG)], S.T_LOG), 'kc': Q.ravel(),
                       'kc_name': [names[k] for k in Q.ravel()], 'correct': Y.ravel(), 'order': np.tile(np.arange(S.T_LOG), S.N_LOG)})
    df.to_parquet(f'{DATA}/{name}.parquet'); S.RHO = 0.05
    print(name, 'edges', int((W['A'] > 0).sum()), 'correct', round(df.correct.mean(), 3), 'KCs seen', df.kc.nunique())


def share(name):
    cfg = WORLDS[name]; S.RHO = cfg['rho']; W = S.load_world(name)
    L = M.MixLearners(W, S.N_LOG, 4242, W['K'] / 3)
    seen = np.zeros((S.N_LOG, W['K']), bool); A = W['A'] > 0; npre = A.sum(0)
    tot = 0; before = 0; fc = {True: [], False: []}
    for t_ in range(S.T_LOG):
        ch = L.walk_choice(); idx = np.arange(S.N_LOG); fa = ~seen[idx, ch]
        unmet = np.array([(A[:, k] & ~L.m[u]).any() for u, k in zip(idx, ch)])
        y = L.step(ch, walk=True); tot += fa.sum(); before += (fa & unmet).sum()
        for f, u_, yy in zip(fa & (npre[ch] > 0), unmet, y):
            if f: fc[bool(u_)].append(yy)
        seen[idx, ch] = True
    S.RHO = 0.05
    return dict(share_all=float(before / tot), correct_if_unmet=float(np.mean(fc[True])), correct_if_met=float(np.mean(fc[False])))


if __name__ == '__main__':
    if sys.argv[1] == 'world':
        for n in WORLDS: gen(n)
    else:
        out = {n: share(n) for n in WORLDS}; json.dump(out, open(f'{OUT}/prereq_share_r24.json', 'w'), indent=1); print(out)
