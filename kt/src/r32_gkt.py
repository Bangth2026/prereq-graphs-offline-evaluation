"""Release 18.0.0: the audit applied to a published graph-based tracer, GKT (Nakagawa et al. 2019; models.GKT, d = 32,
re-implemented in release 3), as a decision model.
Training: conditions gkt_empty (no edges), gkt_auth (the authored or true graph: DBE-KT22 instructor relations oriented
by first encounter, or G* of a simulated world), gkt_authdp (its degree-preserving rewiring, seed 1000 + sub), with --save.
Scoring: gkt_scores(m, q, r, K, n) returns, at the decision positions of r13_controls.DUMP_T, the predicted success P on
every KC (read from GKT's per-KC state) and the expected one-step gain D on each KC itself: after an attempt at k with
outcome y, GKT updates k's state by its self-message (f_self, GRU cell), so p_k' is exact and needs only h_k.
Usage: python r32_gkt.py --data dbe_kt22 --frac 0.5 --sub 0 --cond gkt_auth --rep R --save --out runs_r32/dbe"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import GKT
from r5_controls import rewire
import r13_controls as R13, r24_controls as R24, r20_controls as R20
_b = R24.build


class _A:
    def __init__(s, data, cond): s.data = data; s.cond = cond


def auth_graph(data, df, K):
    cond = 'expert_emb' if data.startswith('dbe_kt22') else 'true_emb'
    return R20.authored(_A(data, cond), df, K).astype(np.float32)


def build(a, K, graph, sup, er):
    if a.cond in ('gkt_empty', 'gkt_auth', 'gkt_authdp'):
        if a.cond == 'gkt_empty': A = np.zeros((K, K), np.float32)
        else:
            A = auth_graph(a.data, a._df, K)
            if a.cond == 'gkt_authdp': A = rewire(A, seed=1000 + a.sub)[0].astype(np.float32)
        return GKT(K, A), A, 'gkt'
    return _b(a, K, graph, sup, er)


R24.build = build
SG = lambda z: 1 / (1 + np.exp(-z))


@torch.no_grad()
def gkt_scores(m, q, r, K, n):
    m.eval(); L = len(R13.DUMP_T); P = np.full((n, L, K), np.nan); D = np.full((n, L, K), np.nan)
    T = max(R13.DUMP_T) + 1; d = m.d; kk = torch.arange(K)
    for i0 in range(0, n, 32):
        b = list(range(i0, min(n, i0 + 32))); B = len(b); qb = q[b, :T]; rb = r[b, :T]
        h = torch.zeros(B, K, d)
        for t in range(T):
            qt = qb[:, t]; valid = qt < K; qc = qt.clamp(max=K - 1)
            x = m.emb_x(torch.where(valid, qt + K * rb[:, t], torch.full_like(qt, 2 * K)))
            hi = h[torch.arange(B), qc]; selfin = torch.cat([hi, x], 1); m_self = m.f_self(selfin)
            ctx = selfin.unsqueeze(1).expand(B, K, 2 * d); pair = torch.cat([ctx, h + m.emb_c.weight.unsqueeze(0)], 2)
            w_out = m.A[qc].unsqueeze(2); w_in = m.A[:, qc].T.unsqueeze(2)
            msg = w_out * m.f_out(pair) + w_in * m.f_in(pair); msg[torch.arange(B), qc] = m_self
            upd = (w_out + w_in).squeeze(2) > 0; upd[torch.arange(B), qc] = True; upd = upd & valid.unsqueeze(1)
            hn = m.cell(msg.reshape(B * K, d), h.reshape(B * K, d)).reshape(B, K, d); h = torch.where(upd.unsqueeze(2), hn, h)
            if t in R13.DUMP_T:
                li = R13.DUMP_T.index(t)
                if t + 1 >= q.shape[1]: continue
                ok = (q[b, t + 1] < K).numpy()
                p = torch.sigmoid(m.out(h + m.emb_c.weight.unsqueeze(0)).squeeze(2))                 # B x K
                g = torch.zeros(B, K)
                for y in (0, 1):
                    xy = m.emb_x(kk + K * y).unsqueeze(0).expand(B, K, d)
                    h2 = m.cell(m.f_self(torch.cat([h, xy], 2)).reshape(B * K, d), h.reshape(B * K, d)).reshape(B, K, d)
                    p2 = torch.sigmoid(m.out(h2 + m.emb_c.weight.unsqueeze(0)).squeeze(2)); g += (p if y else 1 - p) * p2
                for j, bi in enumerate(b):
                    if ok[j]: P[bi, li] = p[j].numpy(); D[bi, li] = (g[j] - p[j]).numpy()
    return P, D


def load_gkt(base, A):
    K = A.shape[0]; m = GKT(K, A); m.load_state_dict(torch.load(f'{base}.pt')); m.eval(); return m


if __name__ == '__main__':
    R24.main()
