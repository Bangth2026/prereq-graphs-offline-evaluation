import sys, json, numpy as np; sys.path.insert(0, 'src')
from r35_ngselect import edge_stats, residualize, load, transition_support
import r14_controls as R14, r20_controls as R20
def dirtest(G, T, W, B=2000, seed=0, use_resid=False):
    S = residualize(T) if use_resid else T
    a, b = np.nonzero(G > 0); ok = (W[a, b] >= 5) & (W[b, a] >= 5) & ~np.isnan(S[a, b]) & ~np.isnan(S[b, a])
    d = (S[a, b] - S[b, a])[ok]
    if len(d) < 3: return None
    obs = d.mean(); rng = np.random.default_rng(seed)
    nv = np.array([(d * rng.choice([-1, 1], len(d))).mean() for _ in range(B)])
    return dict(n=int(len(d)), mean=float(obs), z=float(obs / nv.std()), p=float((1 + (nv >= obs).sum()) / (1 + B)))
for name, frac in [(a, f) for a, f in [(x, float(y)) for x, y in (s.split(':') for s in sys.argv[1:])]]:
    for sub in (0, 1, 2):
        df = load(name, frac, sub); K = int(df.kc.max()) + 1; tr = df[df.split == 'train']; names = R14.kc_names(df, K)
        T, W = edge_stats(tr, K)
        gs = {'transition': (transition_support(tr, K) > 0).astype(np.float32)}
        if name.startswith('junyi'): gs['map'] = R14.junyi_map(names)
        elif name == 'dbe_kt22':
            class A_: cond = 'expert_emb'; data = name
            gs['rel'] = R20.authored(A_, df, K)
        else: gs['planted'] = R20.named_graph(f'{R20.DATA}/{name}_true.json', names)
        out = {g: dirtest(G, T, W) for g, G in gs.items()}
        print(name, frac, sub, {g: (v and (v['n'], round(v['z'], 1))) for g, v in out.items()}, flush=True)
