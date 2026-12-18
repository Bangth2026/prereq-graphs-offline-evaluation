"""Release 11.0.0: runs of the eighth UMUAI version (reviewer report on V7).

Same data pipeline, subsamples, graphs, update budget (at most 2,000 updates, validation every 25, patience 8), training
loop and evaluation as r24_controls.py (CPU, one thread, NT=1); every condition of r24_controls.py passes through
unchanged and reproduces its archived run. Added:

  simpleKT-E (M3 of the reviewer report: the core ladder inside a widely used tracer that is not the author's own).
    simpleKT (Liu et al. 2023) at KC level: one attention block whose queries are the KC embeddings of the next
    attempts, whose keys are the KC embeddings of the past attempts and whose values are KC + response embeddings,
    with fixed sinusoidal positions, a feed-forward block and a two-layer output network on [attention output, target
    KC embedding]. With question identifiers absent at KC level, the Rasch variation of simpleKT reduces to the KC
    embedding. Entry point (E) is the refinement of Eq. (2), exactly as in SAKT-E:
        Z = LN(E + tanh(W_in A_in E) + tanh(W_out A_out E)),
    so the empty graph keeps W_in, W_out and their biases (the empty-graph control of Section 4.3).
    Conditions: skt_empty, skt_uniform, skt_er, skt_dp, skt_support (graph: empty, U, ER(G), DP(G), G).
  --split2  a second learner split (reviewer minor comment 5): the hash split of Section 5.1 with the salt 'split2'
            prepended to the learner id (70/10/20 as before); graphs are cached in graphs_r25_split2. Use a separate
            --out directory; the json records split = 2.
Output: <out>/<tag>.json, <tag>_pred.npz
"""
import sys, os, json, hashlib, math, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_controls
from models import rownorm
SPLIT2 = '--split2' in sys.argv
if SPLIT2:
    sys.argv.remove('--split2')

    def split_of2(u):
        h = int(hashlib.md5(('split2' + str(u)).encode()).hexdigest(), 16) % 100
        return 'train' if h < 70 else ('valid' if h < 80 else 'test')
    _orig = r5_controls.split_of
    assert _orig('x') in ('train', 'valid', 'test')
    r5_controls.split_of = split_of2
import r24_controls as R24
if SPLIT2:
    R24.GR = f'{R24.ROOT}/graphs_r25_split2'; os.makedirs(R24.GR, exist_ok=True)


class SimpleKTE(nn.Module):
    """simpleKT at KC level with the refined KC table of Eq. (2) (entry point E)."""
    def __init__(s, K, A, d=64, heads=4, drop=0.2, L=200):
        super().__init__(); s.K = K; s.d = d
        A = torch.tensor(np.asarray(A), dtype=torch.float32); A.fill_diagonal_(0)
        s.register_buffer('Ain', rownorm(A.T)); s.register_buffer('Aout', rownorm(A))
        s.E = nn.Embedding(K + 1, d, padding_idx=K); s.R = nn.Embedding(2, d)
        s.Win = nn.Linear(d, d); s.Wout = nn.Linear(d, d); s.lnE = nn.LayerNorm(d)
        pe = torch.zeros(L + 1, d); pos = torch.arange(L + 1).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div); s.register_buffer('pe', pe)
        s.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True); s.ln1 = nn.LayerNorm(d)
        s.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Dropout(drop), nn.Linear(2 * d, d)); s.ln2 = nn.LayerNorm(d)
        s.out = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(drop), nn.Linear(d, d // 2), nn.ReLU(), nn.Dropout(drop),
                              nn.Linear(d // 2, 1))
        s.dp = nn.Dropout(drop)

    def kc_repr(s):
        Z = s.E.weight[:s.K]
        Z = s.lnE(Z + torch.tanh(s.Win(s.Ain @ Z)) + torch.tanh(s.Wout(s.Aout @ Z)))
        return torch.cat([Z, torch.zeros(1, Z.size(1), device=Z.device)], 0)

    def forward(s, q, r, qn):
        Z = s.kc_repr(); T = q.size(1); p = s.pe[:T].unsqueeze(0); p1 = s.pe[1:T + 1].unsqueeze(0)
        qc = q.clamp(max=s.K); qnc = qn.clamp(max=s.K)
        k = Z[qc] + p; v = s.dp(Z[qc] + s.R(r)) + p; qq = Z[qnc] + p1
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), 1)
        a, _ = s.att(qq, k, v, attn_mask=mask); h = s.ln1(qq + s.dp(a)); h = s.ln2(h + s.dp(s.ffn(h)))
        return s.out(torch.cat([h, Z[qnc]], 2)).squeeze(2)


_build = R24.build
SKT = {'skt_empty': 'empty', 'skt_uniform': 'uniform', 'skt_er': 'er', 'skt_dp': 'dp', 'skt_support': 'support'}


def build(a, K, graph, sup, er):
    if a.cond in SKT:
        A = graph[SKT[a.cond]]; return SimpleKTE(K, A), A, 'simplekt_e'
    return _build(a, K, graph, sup, er)


R24.build = build

if __name__ == '__main__':
    _dump = json.dump

    def dump(obj, f, *x, **y):
        if isinstance(obj, dict) and 'tag' in obj: obj['split'] = 2 if SPLIT2 else 1
        return _dump(obj, f, *x, **y)
    R24.json.dump = dump
    R24.main()
