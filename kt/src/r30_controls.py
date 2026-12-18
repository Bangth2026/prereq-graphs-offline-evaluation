"""Release 16.0.0 (reviewer report on V5, P1): decision models in the simulated world sim_dbe_mix, for a positive
control of the decision ladder. Adds the conditions true_emb / true_dp_emb with --save (the world's true graph G*
and its degree-preserving rewiring, built as expert_emb in release 14.0.0) and, through r27_controls, their anchored
versions anc_true_emb / anc_true_dp_emb and anc_empty.
Usage: python r30_controls.py --data sim_dbe_mix --frac 0.25 --sub 0 --cond anc_true_emb --rep R --save --out runs_r30/simdec"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r27_controls as R27
import r24_controls as R24
from r5_controls import FKGKT3, rewire
_b27 = R27.build


def build(a, K, graph, sup, er):
    if a.cond in ('true_emb', 'true_dp_emb'):
        import r20_controls as R20
        A = R20.authored(a, a._df, K).astype(np.float32)
        if a.cond == 'true_dp_emb': A = rewire(A, seed=1000 + a.sub)[0].astype(np.float32)
        m = FKGKT3(K, A, recency=False)
        with torch.no_grad(): m.S.zero_()
        return m, A, 'probe'
    return _b27(a, K, graph, sup, er)


R27.build = build; R24.build = build
if __name__ == '__main__':
    R24.main()
