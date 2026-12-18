"""Release 19.0.0 (reviewer report on UMUAI 30.11 V8, M5): the DBE-KT22 instructor relations WITHOUT orientation.
DBE-KT22 lists every instructor relation in both directions (101 of 101 pairs reciprocal), so the published relation is
undirected and carries no direction of its own. Releases 8 to 18 oriented each pair by first encounter (r20_controls.authored).
Conditions added (wrapping r27_controls.py, hence r24_controls.py: same data, subsamples, probe, budget, --save):
  sym_emb     the relations as a symmetric adjacency (both directions of every pair)
  symrw_emb   its degree-preserving rewiring: the first-encounter-oriented graph is rewired (r5_controls.rewire,
              seed 1000 + sub) and symmetrised, so every KC keeps its undirected degree
On dbe_kt22 the base graph is the instructor relations; on a generated corpus (dbe_kt22_bkc_*), its true graph, which is the
same relations oriented by first encounter.
Usage: python r33_controls.py --data dbe_kt22 --frac 0.5 --sub S --cond sym_emb [--rep R] [--save] --out runs_r33/sym"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r27_controls as R27
import r24_controls as R24
import r20_controls as R20
from r5_controls import FKGKT3, rewire
_b = R24.build


class _A:
    def __init__(s, data, cond): s.data = data; s.cond = cond


def oriented(data, df, K):
    return R20.authored(_A(data, 'expert_emb' if data == 'dbe_kt22' else 'true_emb'), df, K).astype(np.float32)


def sym_graph(data, df, K, cond, sub):
    A = oriented(data, df, K)
    if cond == 'symrw_emb': A = rewire(A, seed=1000 + sub)[0].astype(np.float32)
    return np.maximum(A, A.T)


def build(a, K, graph, sup, er):
    if a.cond in ('sym_emb', 'symrw_emb'):
        A = sym_graph(a.data, a._df, K, a.cond, a.sub); m = FKGKT3(K, A, recency=False)
        with torch.no_grad(): m.S.zero_()
        return m, A, 'probe'
    return _b(a, K, graph, sup, er)


R24.build = build
if __name__ == '__main__':
    R24.main()
