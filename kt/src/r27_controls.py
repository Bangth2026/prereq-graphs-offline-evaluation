"""Release 13.0.0: training conditions added for the revision of the first UMUAI 30.11 version (reviewer report on V1).

Wraps r24_controls.py (same data, subsamples, probe, entry point (E), update budget, evaluation, --save) and adds:

  map_dp_emb        the degree-preserving rewiring of the published Junyi map (seed 1000 + sub), as in r20_controls.py,
                    here available with --save so that it can serve as a decision model (M6 of the report).
  anc_<cond>        the ANCHORED probe (M7 of the report): the probe's logit is added to the logit of a performance
                    factors reference fitted on the training learners of the same subsample,
                        logit P = f_probe(history, k) + o(history, k),
                        o = b0 + beta_k + gamma_k log(1 + s_k) + rho_k log(1 + f_k) + w1 log(1 + S) + w2 log(1 + F)
                            + w3 (S + 1) / (S + F + 2),
                    with s_k, f_k the learner's earlier successes and failures on k and S, F those on all KCs (the
                    PA-PFA of r26_papfa.py without prerequisite terms). The reference is fixed (not trained), so the
                    probe learns a residual over a model that already knows KC difficulty, KC-specific practice and the
                    learner's running performance; a graph can then add only what such a model lacks. <cond> is any
                    condition of r24_controls.py (empty, support_emb, dp_emb, er_emb, map_emb) or map_dp_emb.
Output: as r24_controls.py; the json of anchored runs also records the reference's own test AUC (ref_auc,
ref_auc_first) computed on the same predictions.
Usage: python r27_controls.py --data junyi --frac 0.1 --sub S --cond anc_map_emb --out runs_r27/anc [--save] [--rep R]
"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r24_controls as R24
import r14_controls as R14
from r5_controls import FKGKT3, rewire
from train import seqs
from sklearn.linear_model import LogisticRegression

_build = R24.build


def fit_reference(df, K):
    import r26_papfa as PA
    q, r, _ = seqs(df, K, 'train'); X = PA.features(q.numpy(), r.numpy(), K, None)
    m = LogisticRegression(C=1.0, max_iter=3000).fit(PA.design(X, K, False), X[:, 8].astype(int))
    w = m.coef_[0]
    return dict(b0=float(m.intercept_[0]), beta=w[:K], gam=w[K:2 * K], rho=w[2 * K:3 * K], w=w[3 * K:3 * K + 3])


class Anchored(torch.nn.Module):
    def __init__(s, base, ref, K):
        super().__init__(); s.base = base; s.K = K
        pad = lambda v: torch.tensor(np.append(v, 0.0), dtype=torch.float32)
        s.register_buffer('beta', pad(ref['beta'])); s.register_buffer('gam', pad(ref['gam']))
        s.register_buffer('rho', pad(ref['rho'])); s.register_buffer('w', torch.tensor(ref['w'], dtype=torch.float32))
        s.register_buffer('b0', torch.tensor(ref['b0'], dtype=torch.float32))
        s.S = getattr(base, 'S', None)

    def offset(s, a, b, c):
        T = a.shape[1]; valid = (a < s.K)
        tri = torch.tril(torch.ones(T, T, dtype=torch.bool, device=a.device)).unsqueeze(0)
        eq = (c.unsqueeze(2) == a.unsqueeze(1)) & tri & valid.unsqueeze(1)                # [B, t, t'] history t' <= t
        bb = (b == 1).unsqueeze(1)
        sk = (eq & bb).sum(2).float(); fk = (eq & ~bb).sum(2).float()
        S = torch.cumsum(((b == 1) & valid).float(), 1); F = torch.cumsum(((b == 0) & valid).float(), 1)
        cc = torch.clamp(c, max=s.K)
        return (s.b0 + s.beta[cc] + s.gam[cc] * torch.log1p(sk) + s.rho[cc] * torch.log1p(fk)
                + s.w[0] * torch.log1p(S) + s.w[1] * torch.log1p(F) + s.w[2] * (S + 1) / (S + F + 2))

    def forward(s, a, b, c):
        return s.base(a, b, c) + s.offset(a, b, c)


class RefOnly(torch.nn.Module):
    """The reference alone (for its test AUC on the same predictions)."""
    def __init__(s, anc): super().__init__(); s.anc = anc
    def forward(s, a, b, c): return s.anc.offset(a, b, c)


def build(a, K, graph, sup, er):
    if a.cond.startswith('anc_'):
        base_cond = a.cond[4:]; a2 = type(a)(**{**vars(a), 'cond': base_cond}); a2._df = a._df
        m, A, fam = build(a2, K, graph, sup, er)
        ref = fit_reference(a._df, K); return Anchored(m, ref, K), A, 'anchored_' + fam
    if a.cond in ('expert_emb', 'expert_dp_emb'):               # release 14.0.0: DBE-KT22 decision models with --save
        import r20_controls as R20
        A = R20.authored(a, a._df, K)
        if a.cond == 'expert_dp_emb': A = rewire(A, seed=1000 + a.sub)[0].astype(np.float32)
        m = FKGKT3(K, A, recency=False)
        with torch.no_grad(): m.S.zero_()
        return m, A, 'probe'
    if a.cond == 'map_dp_emb':
        A = R14.junyi_map(R14.kc_names(a._df, K)); A = rewire(A, seed=1000 + a.sub)[0].astype(np.float32)
        m = FKGKT3(K, A, recency=False)
        with torch.no_grad(): m.S.zero_()
        return m, A, 'probe'
    return _build(a, K, graph, sup, er)


R24.build = build

if __name__ == '__main__':
    R24.main()
