"""Unit tests of release 13.0.0: the anchored tracer's offset and the calibrated corpus-matched generator."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kt', 'src'))
from r27_controls import Anchored
import r27_cmpc as C
import r26_papfa as PA


def test_anchored_offset_matches_reference_features():
    rng = np.random.default_rng(0); K = 6; T = 12
    ref = dict(b0=0.1, beta=rng.normal(size=K), gam=rng.normal(size=K), rho=rng.normal(size=K), w=rng.normal(size=3))
    m = Anchored(torch.nn.Identity(), ref, K)
    q = rng.integers(0, K, (3, T)); r = rng.integers(0, 2, (3, T)); q[2, 9:] = K
    a, b, c = torch.tensor(q[:, :-1]), torch.tensor(r[:, :-1]), torch.tensor(q[:, 1:])
    off = m.offset(a, b, c).numpy()
    for i in range(3):
        X = PA.features(q[i:i + 1], r[i:i + 1], K, None)          # rows for positions 0..; row t+1 predicts q[t+1]
        for t in range(T - 1):
            if q[i, t + 1] >= K: break
            k, sk, fk, S, F = X[t + 1, :5]; k = int(k)
            z = ref['b0'] + ref['beta'][k] + ref['gam'][k] * np.log1p(sk) + ref['rho'][k] * np.log1p(fk) \
                + ref['w'][0] * np.log1p(S) + ref['w'][1] * np.log1p(F) + ref['w'][2] * (S + 1) / (S + F + 2)
            assert abs(off[i, t] - z) < 1e-4


def _toy(K=5, n=50, T=30, seed=1):
    rng = np.random.default_rng(seed); A = np.zeros((K, K)); A[0, 1] = A[1, 2] = A[0, 3] = 1
    P = dict(beta=rng.normal(0, 0.5, K), gam=np.full(K, 0.2), rho=np.full(K, -0.1), w=np.array([0.1, -0.1, 1.0]), b0=0.0,
             eta=np.array([0.5, 0.1]), A=A)
    return P, rng.integers(0, K, (n, T))


def test_threshold_equals_linear_at_alpha_zero():
    P, Q = _toy()
    assert (C.simulate(Q, P, 0.0, 'linear', 1.0, 0.0) == C.simulate(Q, P, 0.0, 'threshold', 1.0, 0.0)).all()


def test_threshold_raises_success_after_prerequisites():
    P, Q = _toy(n=400, T=40)
    y0 = C.simulate(Q, P, 0.0, 'threshold', 1.0, 0.0).mean(); y1 = C.simulate(Q, P, 3.0, 'threshold', 1.0, 0.0).mean()
    assert y1 > y0


def test_first_attempt_offset_lowers_first_attempts_only():
    P, Q = _toy(n=400, T=40)
    Ya = C.simulate(Q, P, 0.0, 'linear', 1.0, 0.0); Yb = C.simulate(Q, P, 0.0, 'linear', 1.0, -2.0)
    first = np.zeros_like(Q, bool)
    for i in range(Q.shape[0]):
        seen = set()
        for t in range(Q.shape[1]): first[i, t] = Q[i, t] not in seen; seen.add(Q[i, t])
    assert Yb[first].mean() < Ya[first].mean() - 0.1
