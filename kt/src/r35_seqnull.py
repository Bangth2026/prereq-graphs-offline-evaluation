"""Release 21: sequence-preserving answer null for the graph-level audit (Algorithm 2b).
Every learner keeps the real KC sequence; answers are redrawn from an additive logistic model without any cross-KC
dependence, logit P(correct) = theta_u + beta_k + gamma log(1 + earlier attempts of u on k), fitted to the same log
(ridge 1, alternating Newton steps). The graph statistic d(G) = S(G) - mean S(rewirings of G) is computed on the real
answers and on D redrawn logs with the same rewirings; z_seq = (d_real - mean d_null) / sd d_null, p_seq = (1 + #{d_null
>= d_real}) / (1 + D). A graph passes only if its signal exceeds what its sequences alone produce.
Usage: python r35_seqnull.py <corpus> <frac> <sub> [D]   (corpus a09 | a12 uses a random half of learners when sub >= 0,
all learners when sub = -1)"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r35_ngselect import edge_stats, residualize, load, transition_support, rewire, OUT
import r14_controls as R14, r20_controls as R20
ROOT = os.path.dirname(OUT)


def load_assist(tag, sub):
    if tag == 'a09':
        d = pd.read_csv('/tmp/asst09/non_skill_builder_2009_10.csv', low_memory=False, encoding='latin-1'); d['t'] = d['order_id']
    else:
        d = pd.read_parquet('/tmp/asst12/a12_slim.parquet'); d['t'] = pd.to_datetime(d['start_time'], errors='coerce')
    d = d[(d['original'] == 1) & d['skill_id'].notna() & ~d['type'].astype(str).str.startswith('Random')].copy()
    d['skill_id'] = d['skill_id'].astype(str).str.split('_').str[0]; d['correct'] = (d['correct'] >= 1).astype(int)
    G0 = json.load(open(f'{ROOT}/results_r34/graph_{tag}_s10.json'))
    names = sorted(set(d.skill_id) | set(G0) | {a for v in G0.values() for a in v}); idx = {n: i for i, n in enumerate(names)}; K = len(names)
    d = d.sort_values(['user_id', 't']); d = d.groupby('user_id', sort=False).head(200)
    tr = pd.DataFrame(dict(user=d.user_id.values, kc=d.skill_id.map(idx).values, correct=d.correct.values))
    if sub >= 0:
        us = np.array(sorted(tr.user.unique())); keep = set(np.random.default_rng(12345 + sub).choice(us, len(us) // 2, replace=False))
        tr = tr[tr.user.isin(keep)].reset_index(drop=True)
    G = np.zeros((K, K), np.float32)
    for b, A in G0.items():
        for a in A: G[idx[a], idx[b]] = 1
    return tr, K, {'transition': G}


def fit_additive(u, k, x, y, nu, nk, iters=40, lam=1.0, slopes=False):
    """slopes=True adds a learner-specific practice slope g_u (ridge-shrunk to the common gamma): learners who learn
    faster on every KC, a source of cross-KC association that involves no prerequisite."""
    th = np.zeros(nu); be = np.zeros(nk); ga = 0.0; gu = np.zeros(nu)
    eta = lambda: th[u] + be[k] + (ga + gu[u]) * x
    for _ in range(iters):
        p = 1 / (1 + np.exp(-eta()))
        th += (np.bincount(u, y - p, nu) - lam * th) / (np.bincount(u, p * (1 - p), nu) + lam)
        p = 1 / (1 + np.exp(-eta()))
        be += (np.bincount(k, y - p, nk) - lam * be) / (np.bincount(k, p * (1 - p), nk) + lam)
        p = 1 / (1 + np.exp(-eta()))
        ga += float(((y - p) * x).sum() / ((p * (1 - p) * x * x).sum() + 1e-9))
        if slopes:
            p = 1 / (1 + np.exp(-eta()))
            gu += (np.bincount(u, (y - p) * x, nu) - lam * gu) / (np.bincount(u, p * (1 - p) * x * x, nu) + lam)
    return 1 / (1 + np.exp(-eta())), ga


def dirstat(G, T, W):
    """Orientation statistic: mean of T(A,B) - T(B,A) over edges A->B testable in both directions (Algorithm 5)."""
    a, b = np.nonzero(G > 0); ok = (W[a, b] >= 5) & (W[b, a] >= 5) & ~np.isnan(T[a, b]) & ~np.isnan(T[b, a])
    d = (T[a, b] - T[b, a])[ok]
    return (float(d.mean()), int(ok.sum()), d) if ok.sum() >= 3 else (np.nan, int(ok.sum()), d)


def dstat(G, T, W, Hs):
    Rz = residualize(T); ok = (W >= 5) & ~np.isnan(Rz)
    nv = np.array([np.mean(Rz[H & ok]) for H in Hs if (H & ok).any()])
    return float(np.mean(Rz[(G > 0) & ok]) - nv.mean()), float(nv.std(ddof=1))


def _main():
    global SLOPES, TAG
    name, frac, sub = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); D = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    SLOPES = len(sys.argv) > 5 and sys.argv[5] == 'slopes'; TAG = 'seqnull2' if SLOPES else 'seqnull'
    if name in ('a09', 'a12'):
        tr, K, graphs = load_assist(name, sub)
    else:
        df = load(name, frac, sub); K = int(df.kc.max()) + 1; tr = df[df.split == 'train'].reset_index(drop=True); names = R14.kc_names(df, K)
        graphs = {'transition': (transition_support(tr, K) > 0).astype(np.float32)}
        if name in ('junyi',) or name.startswith('junyi_'): graphs['map'] = R14.junyi_map(names)
        elif name == 'dbe_kt22':
            class A_: cond = 'expert_emb'; data = name
            graphs['relations'] = R20.authored(A_, df, K)
        elif name.startswith('dbe_kt22_') or name.startswith('sim_'):
            graphs['planted'] = R20.named_graph(f'{R20.DATA}/{name}_true.json', names)
    tr = tr.reset_index(drop=True)
    u = pd.factorize(tr.user)[0]; k = tr.kc.values.astype(int); y = tr.correct.values.astype(float)
    x = np.log1p(tr.groupby([tr.user, tr.kc]).cumcount().values.astype(float))
    p, ga = fit_additive(u, k, x, y, u.max() + 1, K, slopes=SLOPES)
    T, W = edge_stats(tr, K)
    Hs = {g: [rewire(G, seed=7000 + max(sub, 0) + r)[0] > 0 for r in range(200)] for g, G in graphs.items()}
    res = dict(corpus=name, frac=frac, sub=sub, learners=int(tr.user.nunique()), answers=int(len(tr)), gamma=ga, D=D)
    real = {g: dstat(G, T, W, Hs[g]) for g, G in graphs.items()}
    dreal = {g: dirstat(G, T, W) for g, G in graphs.items()}; dnull = {g: [] for g in graphs}
    nulls = {g: [] for g in graphs}; rng = np.random.default_rng(500 + max(sub, 0))
    for dd in range(D):
        t2 = tr.copy(); t2['correct'] = (rng.random(len(p)) < p).astype(int); T2, W2 = edge_stats(t2, K)
        for g, G in graphs.items(): nulls[g].append(dstat(G, T2, W2, Hs[g])[0]); dnull[g].append(dirstat(G, T2, W2)[0])
    for g in graphs:
        dr, sdr = real[g]; nv = np.array(nulls[g])
        res[g] = dict(d_real=dr, z_rewire=dr / sdr if sdr > 0 else None, d_null_mean=float(nv.mean()), d_null_sd=float(nv.std(ddof=1)),
                      z_rewire_null_mean=float(nv.mean() / sdr) if sdr > 0 else None,
                      z_seq=float((dr - nv.mean()) / nv.std(ddof=1)), p_seq=float((1 + (nv >= dr).sum()) / (1 + D)))
        dm, nd, dd = dreal[g]; dn = np.array(dnull[g], float); fl = np.random.default_rng(1).choice([-1, 1], (2000, len(dd)))
        res[g].update(dir_pairs=nd, dir_real=dm, dir_null_mean=float(np.nanmean(dn)), dir_null_sd=float(np.nanstd(dn, ddof=1)),
                      z_dir_seq=float((dm - np.nanmean(dn)) / np.nanstd(dn, ddof=1)) if nd >= 3 else None,
                      z_dir_flip=float(dm / (fl * dd).mean(1).std()) if nd >= 3 else None)
    json.dump(res, open(f'{OUT}/{TAG}_{name}_f{int(frac*100)}_s{sub}.json', 'w'), indent=1); print(json.dumps(res))


if __name__ == '__main__':
    _main()
