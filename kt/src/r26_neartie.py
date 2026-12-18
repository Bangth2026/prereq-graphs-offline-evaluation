"""Release 12.0.0: agreement of target-rule choices within the near-tie set (reviewer report on V8, minor 10).

From the archived candidate scores of the decision models at 25% of the training learners, subsample 0 (runs_r13 and
runs_r14: control seeds 0, 1, 2 and the support graph seeds 0, 1, 2; first 400 test learners at positions 10, 25, 50,
100, 150; candidates = KCs not yet attempted), for every pair of models A, B:
  same       share of decision points at which A and B choose the same KC (target rule, tau = 0.65);
  in_band    share at which B's choice lies in A's near-tie band {k : |p_A(k) - tau| <= min_k |p_A(k) - tau| + eps},
             averaged over both orders (A, B) and (B, A);
  band_size  mean size of the band; chance_in_band = mean of band size / number of candidates (B choosing uniformly).
eps = 0.01 and 0.02. Pairs: seeds of the control (three pairs) and graph-control with seeds crossed (six pairs).
Output: results_r26/neartie.json
"""
import os, sys, json, itertools, numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r26'
CORP = ['assist09', 'assist12', 'assist15', 'assist17', 'junyi', 'algebra05', 'eedi', 'ednet', 'bridge06', 'statics11']
TAU = 0.65


def path(c, cond, rep):
    for d in ('runs_r13', 'runs_r14'):
        p = f'{REPO}/{d}/{c}__f25__s0__{cond}' + (f'__rep{rep}' if rep else '') + '__steps_cand.npz'
        if os.path.exists(p): return p


def main():
    out = {}
    for c in CORP:
        S = {}; seen = None
        for cond in ('empty', 'support'):
            for rep in (0, 1, 2):
                p = path(c, cond, rep)
                if p: z = np.load(p); S[(cond, rep)] = z['score']; seen = z['seen'] if seen is None else seen
        if ('empty', 0) not in S: continue
        cand = ~seen & np.isfinite(S[('empty', 0)])
        for k in S: cand &= np.isfinite(S[k])
        ok = cand.sum(2) >= 2
        res = {}
        pairs = {'seeds': [(('empty', a), ('empty', b)) for a, b in itertools.combinations((0, 1, 2), 2)],
                 'crossed': [(('support', a), ('empty', b)) for a in (0, 1, 2) for b in (0, 1, 2) if a != b]}
        for eps in (0.01, 0.02):
            for nm, pl in pairs.items():
                same = []; inb = []; size = []; chance = []
                for A, B in pl:
                    if A not in S or B not in S: continue
                    for X, Y in ((A, B), (B, A)):
                        dX = np.where(cand, np.abs(S[X] - TAU), np.inf); dY = np.where(cand, np.abs(S[Y] - TAU), np.inf)
                        cX = dX.argmin(2); cY = dY.argmin(2); band = dX <= dX.min(2, keepdims=True) + eps
                        i, l = np.nonzero(ok)
                        same.append((cX[i, l] == cY[i, l]).mean()); inb.append(band[i, l, cY[i, l]].mean())
                        size.append(band[i, l].sum(1).mean()); chance.append((band[i, l].sum(1) / cand[i, l].sum(1)).mean())
                res[f'{nm}|{eps:g}'] = dict(same=float(np.mean(same)), in_band=float(np.mean(inb)), band_size=float(np.mean(size)),
                                            chance_in_band=float(np.mean(chance)), candidates=float(cand[ok].sum(-1).mean()) if False else float(cand.sum(2)[ok].mean()))
        out[c] = res
        print(c, {k: (round(v['same'], 3), round(v['in_band'], 3), round(v['band_size'], 1), round(v['chance_in_band'], 3)) for k, v in res.items()})
    S = {}
    for k in next(iter(out.values())):
        S[k] = {m: float(np.mean([out[c][k][m] for c in out])) for m in ('same', 'in_band', 'band_size', 'chance_in_band', 'candidates')}
    out['_mean'] = S; print(json.dumps(S, indent=1))
    json.dump(out, open(f'{OUT}/neartie.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
