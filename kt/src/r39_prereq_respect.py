"""Release 39.0.3: a judge-free, learner-facing reading of the decision ladder (no new training runs).

At the decision points of r33_ladder.py (same corpora, subsamples, decision models, seeds and points), we ask what a
teacher would see: how often does a decision model, with no gate, offer a KC whose prerequisites on the authored map the
student has not yet passed (the passed-gate criterion: last two answers on each prerequisite correct)? The share is
computed for every decision model and seed under the gain and the target rule, for a random choice among the candidates,
and for the PFA reference; the effect of the map as model input is the difference of shares (map minus empty, map minus
rewired), with a 95% interval from a two-level bootstrap over test students and seeds (2,000 draws).
Usage: python r39_prereq_respect.py junyi 0   (also junyi 1, dbe_kt22 0, dbe_kt22 1)
Output: results_r39/prereq_respect_<corpus>_s<sub>.json"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(f'{HERE}/r33_ladder.py', encoding='utf-8').read()
cut = src.index('# ------------------------------------------------------------------ decision points, gates')
exec(compile(src[:cut], 'r33_ladder_setup', 'exec'))          # models, scores and judges exactly as in r33_ladder.py

seen = np.zeros((n, len(R13.DUMP_T), K), bool)
for i in range(n):
    for l, t in enumerate(R13.DUMP_T):
        h = qq[i, :t + 1]; seen[i, l, h[h < K]] = True
ok = np.ones(seen.shape[:2], bool)
for v in list(M.values()) + list(NN.values()): ok &= ~np.isnan(v[0][..., 0])
pts = [(i, l) for i, l in zip(*np.nonzero(((~seen).sum(2) >= 2) & ok))]; grp = np.array([i for i, _ in pts])
ug, gi = np.unique(grp, return_inverse=True); NG = len(ug)
Ab = Aauth[:K, :K] > 0
CAND, BLOCK = {}, {}
for i, l in pts:
    t = R13.DUMP_T[l]; h = qq[i, :t + 1]; y = rn[i, :t + 1]; passed = np.zeros(K, bool); hist = {}
    for k_, y_ in zip(h, y):
        if k_ < K: hist.setdefault(k_, []).append(y_)
    for k_, ys in hist.items(): passed[k_] = len(ys) >= 2 and ys[-1] == 1 and ys[-2] == 1
    idx = np.flatnonzero(~seen[i, l]); CAND[(i, l)] = idx
    BLOCK[(i, l)] = (Ab[:, idx] & ~passed[:, None]).any(0)   # candidate has an unpassed prerequisite on the map
out = dict(corpus=corpus, sub=sub, points=len(pts), learners=int(NG),
           random_share=float(np.mean([BLOCK[p].mean() for p in pts])),
           share_points_any_blocked=float(np.mean([BLOCK[p].any() for p in pts])), rules={})
for rule in ('gain', 'target'):
    pick = lambda Pm, Dm, i, l, c_: int(np.argmin(np.abs(Pm[i, l, c_] - TAU))) if rule == 'target' else int(np.argmax(Dm[i, l, c_]))
    V = {}
    for key, (Pm, Dm) in M.items():
        V[key] = np.array([float(BLOCK[(i, l)][pick(Pm, Dm, i, l, CAND[(i, l)])]) for i, l in pts])
    GS = {k: np.bincount(gi, weights=v, minlength=NG) for k, v in V.items()}; cnt = np.bincount(gi, minlength=NG)
    R = dict(reference=float(V[('reference', 0)].mean()), families={})
    for fam, (cl, ns) in FAM.items():
        ctrl, au, dp = cl
        shares = {c: [float(V[(c, x)].mean()) for x in range(ns)] for c in cl}
        rb = np.random.default_rng(0); E = {}
        for name, (a_, b_) in {'map - empty': (au, ctrl), 'map - rewired': (au, dp)}.items():
            bo = []
            for _ in range(2000):
                ii = rb.integers(0, NG, NG); cc = cnt[ii].sum()
                bo.append(np.mean([GS[(a_, x)][ii].sum() / cc for x in rb.integers(0, ns, ns)])
                          - np.mean([GS[(b_, x)][ii].sum() / cc for x in rb.integers(0, ns, ns)]))
            E[name] = dict(diff=float(np.mean(shares[a_]) - np.mean(shares[b_])), lo=float(np.quantile(bo, .025)), hi=float(np.quantile(bo, .975)))
        R['families'][fam] = dict(shares=shares, effects=E)
    out['rules'][rule] = R
os.makedirs(f'{ROOT}/results_r39', exist_ok=True)
json.dump(out, open(f'{ROOT}/results_r39/prereq_respect_{corpus}_s{sub}.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'rules'}))
for rule, R in out['rules'].items():
    print(rule, 'reference', round(R['reference'], 3))
    for fam, F in R['families'].items():
        print('  ', fam, {c: round(float(np.mean(s)), 3) for c, s in F['shares'].items()},
              {k: (round(e['diff'], 3), round(e['lo'], 3), round(e['hi'], 3)) for k, e in F['effects'].items()})
