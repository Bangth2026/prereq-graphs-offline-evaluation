"""Release 22: does a GraphAudit verdict predict the learning gain of a graph-gated policy? A simulated online A/B study.
For four simulated worlds with a known graph G* (sim_dbe, sim_dbe_mix, sim_pfa_mix, sim_pfa_mix0) and five candidate
graphs (G*, G* reversed, G* randomly oriented, a degree-preserving rewiring of G*, the transition-built graph of the
world's logs), plus no gate:
  audit <world> <frac> <sub> : GraphAudit tiers (rewired null, sequence null, orientation) for all five graphs on the
                               world's logs (frac 1.0 = all training learners; 0.5 = halves), 20 redraws, 200 rewirings
  loop <world>               : closed loop with 1,000 fresh learners (seed 777): 20 warm-up steps of the curriculum walk,
                               then 60 steps of a graph-gated sequencer: among KCs not yet passed (last two answers
                               correct) choose uniformly among those whose prerequisites in the candidate graph are all
                               passed (all KCs not passed if none is open). Same learners and choice streams for every
                               graph (common random numbers). Outcome: KCs mastered at the end minus at the start of the
                               adaptive phase (true state); effect of each graph = gain minus gain without a gate, paired
                               over learners, 95% normal interval.
Outputs: results_r36/audit_<world>_f<pct>_s<sub>.json, results_r36/loop_<world>.json"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r20_sim as S, r22_sim as M, r25_sim as P
from r35_ngselect import edge_stats, load, transition_support, rewire
from r35_seqnull import fit_additive, dstat, dirstat
import r14_controls as R14, r20_controls as R20
OUT = f'{S.ROOT}/results_r36'; os.makedirs(OUT, exist_ok=True)
WORLDS = ('sim_dbe', 'sim_dbe_mix', 'sim_pfa_mix', 'sim_pfa_mix0')


def graphs(world, names, K, tr=None):
    W = S.load_world(world); A = (W['A'] > 0).astype(np.float32)[:K, :K]
    rnd = R20.named_graph(f'{R20.DATA}/sim_dbe_mixrnd_true.json', names)
    g = {'true': A, 'reversed': A.T.copy(), 'random_orientation': rnd, 'rewired': rewire(A, seed=1)[0].astype(np.float32)}
    if tr is not None: g['transition'] = (transition_support(tr, K) > 0).astype(np.float32)
    return g


def audit(world, frac, sub, D=20):
    df = load(world, frac, sub); K = int(df.kc.max()) + 1; tr = df[df.split == 'train'].reset_index(drop=True); names = R14.kc_names(df, K)
    G = graphs(world, names, K, tr if frac == 1.0 else load(world, 1.0, 0).query("split == 'train'"))
    u = pd.factorize(tr.user)[0]; k = tr.kc.values.astype(int); y = tr.correct.values.astype(float)
    x = np.log1p(tr.groupby([tr.user, tr.kc]).cumcount().values.astype(float))
    p, _ = fit_additive(u, k, x, y, u.max() + 1, K); T, W = edge_stats(tr, K)
    Hs = {n: [rewire(A, seed=7000 + sub + r)[0] > 0 for r in range(200)] for n, A in G.items()}
    real = {n: dstat(A, T, W, Hs[n]) for n, A in G.items()}; dreal = {n: dirstat(A, T, W)[0] for n, A in G.items()}
    nul = {n: [] for n in G}; dnul = {n: [] for n in G}; rng = np.random.default_rng(500 + sub)
    for _ in range(D):
        t2 = tr.copy(); t2['correct'] = (rng.random(len(p)) < p).astype(int); T2, W2 = edge_stats(t2, K)
        for n, A in G.items(): nul[n].append(dstat(A, T2, W2, Hs[n])[0]); dnul[n].append(dirstat(A, T2, W2)[0])
    res = dict(world=world, frac=frac, sub=sub, learners=int(tr.user.nunique()))
    for n in G:
        dr, sd = real[n]; nv = np.array(nul[n]); dn = np.array(dnul[n])
        res[n] = dict(z_rewire=dr / sd, z_seq=float((dr - nv.mean()) / nv.std(ddof=1)),
                      z_dir_seq=float((dreal[n] - np.nanmean(dn)) / np.nanstd(dn, ddof=1)))
    json.dump(res, open(f'{OUT}/audit_{world}_f{int(frac * 100)}_s{sub}.json', 'w'), indent=1); print(json.dumps(res))


def learners(world, W, n, seed):
    if world == 'sim_dbe': return S.Learners(W, n, seed)
    if world == 'sim_dbe_mix': return M.MixLearners(W, n, seed, W['K'] / 3)
    P.RHO = 1.0 if world == 'sim_pfa_mix0' else 0.05
    return P.PFALearners(W, n, seed, W['K'] / 3)


def loop(world, N=2000, WARM=20, HZ=60):
    W = S.load_world(world); K = W['K']; df = load(world, 1.0, 0); tr = df[df.split == 'train']
    names = R14.kc_names(df, K); G = graphs(world, names, K, tr); G['none'] = np.zeros((K, K), np.float32)
    out = {}
    for gname, A in G.items():
        L = learners(world, W, N, 777); pre = [np.flatnonzero(A[:, k] > 0) for k in range(K)]
        last = -np.ones((N, K, 2), int)
        for t in range(WARM):
            ch = L.walk_choice(); y = L.step(ch, walk=True)
            for u in range(N): last[u, ch[u]] = (last[u, ch[u], 1], y[u])
        m0 = L.m.sum(1).astype(float)
        for t in range(HZ):
            passed = (last == 1).all(2); ch = np.zeros(N, int)
            for u in range(N):
                r = np.random.default_rng([777, u, t]); cand = np.flatnonzero(~passed[u])
                if len(cand) == 0: cand = np.arange(K)
                op = [c for c in cand if passed[u, pre[c]].all()]
                pool = op if op else cand; ch[u] = pool[int(r.random() * len(pool))]
            y = L.step(ch)
            for u in range(N): last[u, ch[u]] = (last[u, ch[u], 1], y[u])
        out[gname] = (L.m.sum(1) - m0).tolist(); print(world, gname, round(float(np.mean(out[gname])), 3), flush=True)
    res = dict(world=world, N=N, warm=WARM, horizon=HZ, mean_gain={g: float(np.mean(v)) for g, v in out.items()})
    def eff(a, b):
        d = np.array(a) - np.array(b); m = float(d.mean()); h = 1.96 * float(d.std(ddof=1)) / np.sqrt(len(d)); return dict(mean=m, ci=[m - h, m + h])
    res['effect_vs_none'] = {g: eff(v, out['none']) for g, v in out.items() if g != 'none'}
    res['effect_vs_rewired'] = {g: eff(v, out['rewired']) for g, v in out.items() if g not in ('none', 'rewired')}
    json.dump(res, open(f'{OUT}/loop_{world}.json', 'w'), indent=1); print(json.dumps(res['effect_vs_rewired']))


if __name__ == '__main__':
    if sys.argv[1] == 'audit': audit(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))
    else: loop(sys.argv[2])
