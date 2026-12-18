"""Unit tests of release 12.0.0: cross-fitted folds, the corpus-matched generator and the PA-PFA judge."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kt', 'src'))


def test_crossfit_partition():
    sys.argv = ['x', '--fold', '0']
    import r26_controls as C
    users = [f'u{i}' for i in range(5000)]
    test_sets = [set(u for u in users if C.split_cf(u, f) == 'test') for f in range(5)]
    allt = set().union(*test_sets)
    assert allt == set(users)                                  # every learner is a test learner once
    assert sum(len(t) for t in test_sets) == len(users)        # and only once
    for f in range(5):
        lab = [C.split_cf(u, f) for u in users]
        share = {k: lab.count(k) / len(users) for k in ('train', 'valid', 'test')}
        assert abs(share['test'] - 0.2) < 0.03 and abs(share['valid'] - 0.1) < 0.03


def _params(K=6, seed=0):
    rng = np.random.default_rng(seed); A = np.zeros((K, K), np.float32); A[0, 1] = A[1, 2] = A[0, 3] = 1
    return dict(beta=rng.normal(0, .3, K), gam=np.full(K, .2), rho=np.full(K, -.1), w=np.array([.1, -.2, .5]), b0=0.0,
                eta=np.array([2.0, 0.0]), A=A)


def test_alpha_zero_ignores_prerequisites():
    import r26_papfa as P
    p = _params(); K = 6; Q = np.tile(np.array([2, 1, 0, 0, 1, 2]), (200, 1))
    Y0 = P.simulate(Q, p, 0.0, 0.0, seed=1)
    p2 = dict(p); p2['A'] = np.zeros_like(p['A'])
    Y0b = P.simulate(Q, p2, 0.0, 0.0, seed=1)
    assert (Y0 == Y0b).all()                                   # with alpha = 0 the graph has no effect on the draws


def test_alpha_raises_success_after_prerequisites():
    import r26_papfa as P
    p = _params(); Q = np.tile(np.array([0, 0, 1]), (4000, 1))      # KC 1 after its prerequisite 0 practised twice
    lo = P.simulate(Q, p, 0.0, 0.0, seed=2)[:, 2].mean(); hi = P.simulate(Q, p, 3.0, 0.0, seed=2)[:, 2].mean()
    assert hi > lo


def test_judge_gain_includes_successors():
    import r26_papfa_dec as D
    p = _params(); K = 6
    s = np.zeros(K); f = np.zeros(K); last = np.zeros((K, 2), int); att = np.zeros(K, bool)
    last[0] = (0, 1); att[0] = True; s[0] = 1                 # one correct answer on KC 0: a second one passes it
    _, V1, _ = D.judge(p, 1.0, s, f, last, att); _, V0, _ = D.judge(p, 0.0, s, f, last, att)
    assert V1[0] > V0[0]                                       # practising a prerequisite helps its successors only if alpha > 0
