"""Unit test of release 14.0.0: the anchored tracer's one-step rollout used by the gain rule equals re-running the model
on the explicitly extended history."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kt', 'src'))


def test_anchored_rollout_equals_forward():
    import r28_decision as D
    from r5_controls import FKGKT3
    from r27_controls import Anchored
    torch.manual_seed(0); rng = np.random.default_rng(0); K = 8
    ref = dict(b0=0.2, beta=rng.normal(size=K), gam=rng.normal(size=K), rho=rng.normal(size=K), w=rng.normal(size=3))
    m = Anchored(FKGKT3(K, (rng.random((K, K)) < 0.3).astype(np.float32), recency=False), ref, K); m.eval()
    q = rng.integers(0, K, (2, 9)); r = rng.integers(0, 2, (2, 9))
    p, p0, p1 = D.rollout(m.base, q, r); o, o0, o1 = D.ref_logits(ref, q, r, K)
    P = D.SG(D.LG(p) + o); P0 = D.SG(D.LG(p0) + o0); P1 = D.SG(D.LG(p1) + o1)
    with torch.no_grad():
        for k in range(K):
            c = torch.tensor(np.concatenate([q[:, 1:], np.full((2, 1), k)], 1))
            assert np.abs(torch.sigmoid(m(torch.tensor(q), torch.tensor(r), c))[:, -1].numpy() - P[:, k]).max() < 1e-5
            for y, PP in ((0, P0), (1, P1)):
                a2 = torch.tensor(np.concatenate([q, np.full((2, 1), k)], 1)); b2 = torch.tensor(np.concatenate([r, np.full((2, 1), y)], 1))
                c2 = torch.tensor(np.concatenate([q[:, 1:], np.full((2, 1), k), np.full((2, 1), k)], 1))
                assert np.abs(torch.sigmoid(m(a2, b2, c2))[:, -1].numpy() - PP[:, k]).max() < 1e-5
