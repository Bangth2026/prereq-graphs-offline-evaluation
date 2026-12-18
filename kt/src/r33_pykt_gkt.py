"""Release 19.0.0 (reviewer report on V8, M8): is the re-implemented GKT (models.GKT, release 3) a fair stand-in for GKT?
The GKT of pyKT (pykt-toolkit 0.0.38, installed from PyPI, pykt.models.gkt: two-layer MLPs with batch norm, erase-add
gate, GRU cell, prediction from the per-KC state) is trained with the same data, subsample, budget, early stopping and
evaluation as every other tracer here (r24_controls.py), with the graphs of r32_gkt.py:
  pykt_empty (no edges), pykt_auth (authored relations as in r32_gkt.auth_graph), pykt_authdp (rewiring, seed 1000 + sub),
  pykt_dense (pyKT's default 'dense' graph: 1/(K-1) off the diagonal).
hidden_dim = emb_size = 32 (as models.GKT), dropout 0.2. pyKT pads with -1 and predicts the KC at step t+1 from the
state after step t; the wrapper maps our padding (K) to -1 and returns logits.
Usage: python r33_pykt_gkt.py --data dbe_kt22 --frac 0.5 --sub 0 --cond pykt_auth --rep R --bs 64 --out runs_r33/pykt"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util, sysconfig
_spec = importlib.util.spec_from_file_location('pykt_gkt', os.path.join(sysconfig.get_paths()['purelib'], 'pykt', 'models', 'gkt.py'))
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod); PGKT = _mod.GKT   # the module alone: pykt/__init__ needs a GUI toolkit
from r5_controls import rewire
import r24_controls as R24
import r32_gkt as G32
_b = R24.build


class PyKTGKT(torch.nn.Module):
    def __init__(s, K, A):
        super().__init__(); s.K = K
        s.g = PGKT(K, 32, 32, graph_type='dense', graph=torch.tensor(A, dtype=torch.float32), dropout=0.2)

    def forward(s, q, r, qn):
        full = torch.cat([q, qn[:, -1:]], 1); full = torch.where(full >= s.K, torch.full_like(full, -1), full)
        rr = torch.cat([r, torch.zeros_like(r[:, -1:])], 1); rr = torch.where(full < 0, torch.zeros_like(rr), rr)
        p = torch.nan_to_num(s.g(full, rr), nan=0.5).clamp(1e-5, 1 - 1e-5)
        return torch.log(p) - torch.log1p(-p)


def build(a, K, graph, sup, er):
    if a.cond.startswith('pykt_'):
        if a.cond == 'pykt_empty': A = np.zeros((K, K), np.float32)
        elif a.cond == 'pykt_dense': A = (np.ones((K, K)) - np.eye(K)).astype(np.float32) / (K - 1)
        else:
            A = G32.auth_graph(a.data, a._df, K)
            if a.cond == 'pykt_authdp': A = rewire(A, seed=1000 + a.sub)[0].astype(np.float32)
        return PyKTGKT(K, A), (A > 0).astype(np.float32), 'pykt_gkt'
    return _b(a, K, graph, sup, er)


R24.build = build
if __name__ == '__main__':
    R24.main()
