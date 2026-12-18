"""Release 11.0.0: how much of a log-built graph curriculum order explains (reviewer comments on V7: report 2, M3;
report 1, point 4). No training.

For every corpus, the support graph G of Eq. (2) is built from the training learners of subsample 0 at 10% and from
all training learners (G100). Each is compared with
  C_m   the curriculum-succession graph: KCs ordered by the mean rank at which the same training learners first meet
        them (Algorithm 4), an edge from every KC to each of the next m KCs in that order; m is set so that C_m has
        at least as many edges as G (m = ceil(|G| / K)), so C_m is the densest graph of pure curriculum order of G's size;
  M     the authored map where a corpus has one (Junyi: published prerequisites; DBE-KT22: instructor relations,
        oriented from the KC met earlier to the one met later, as in Section 4.6);
  F     the first-encounter succession graph: the |G| most frequent pairs (a, b) in which b is the next new KC that a
        training learner meets after a, in their more frequent direction (curriculum order as each learner meets it,
        without repeats or reviews);
  units the curriculum unit named by the release (same unit), where there is one.
Reported: |G|, the share of G's edges that point forward in curriculum order, the median curriculum distance of its
edges (positions), the share inside C_m, inside one unit, inside M, inside C_m or M, and in none of them; for an
Erdos-Renyi graph of the same size (seed 2000) the same shares, as chance references.
Output: results_r25/overlap.json
"""
import os, sys, json, math, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load, transition_support
from r6_controls import erdos_renyi
import r14_controls as R14
import r20_controls as R20
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r25'; os.makedirs(OUT, exist_ok=True)
CORP = ['assist09', 'assist12', 'assist15', 'assist17', 'junyi', 'algebra05', 'eedi', 'ednet', 'bridge06', 'statics11', 'dbe_kt22']


def shares(A, pos, m, unit, M, Fs=None):
    e = np.argwhere(A > 0); n = len(e)
    if n == 0: return None
    d = pos[e[:, 1]] - pos[e[:, 0]]; Z = np.zeros(n, bool)
    inC = (d > 0) & (d <= m)
    o = dict(edges=int(n), forward=float((d > 0).mean()), median_abs_distance=float(np.median(np.abs(d))), in_C=float(inC.mean()))
    inF = Z
    if Fs is not None:
        inF = Fs[e[:, 0], e[:, 1]] > 0; o['in_F'] = float(inF.mean()); o['in_F_either_direction'] = float((inF | (Fs[e[:, 1], e[:, 0]] > 0)).mean())
    inU = Z
    if unit is not None:
        inU = (unit[e[:, 0]] == unit[e[:, 1]]) & (unit[e[:, 0]] != 'None'); o['same_unit'] = float(inU.mean())
    inM = Z
    if M is not None:
        inM = M[e[:, 0], e[:, 1]] > 0; inMr = M[e[:, 1], e[:, 0]] > 0
        o.update(in_M=float(inM.mean()), in_M_reversed=float(inMr.mean()), in_M_not_F_not_unit=float((inM & ~inF & ~inU).mean()))
    o['in_F_or_unit'] = float((inF | inU).mean())
    o['in_none'] = float((~inF & ~inU & ~inM & ~inC).mean())
    return o


def first_succession(tr, K, n):
    """F: the n most frequent pairs (a, b) in which b is the next new KC a training learner meets after a, kept in their
    more frequent direction: curriculum order as each learner meets it, without repeats or reviews."""
    T = np.zeros((K, K))
    for _, g in tr.groupby('user', sort=False):
        q = pd.unique(g.kc.values)
        if len(q) > 1: np.add.at(T, (q[:-1], q[1:]), 1)
    D = np.where(T > T.T, T, 0); np.fill_diagonal(D, 0)
    F = np.zeros((K, K), np.float32); idx = np.argsort(-D, axis=None)[:n]
    r, c = np.unravel_index(idx, D.shape); keep = D[r, c] > 0; F[r[keep], c[keep]] = 1
    return F


def corpus(c):
    out = {}
    for frac in (0.1, 1.0):
        df = load(c, frac, 0); K = int(df.kc.max()) + 1; tr = df[df.split == 'train']
        G = (transition_support(tr, K) > 0).astype(np.float32)
        rank = R14.first_encounter_rank(tr, K); rank = np.where(np.isfinite(rank), rank, 2.0)
        order = np.lexsort((np.arange(K), rank)); pos = np.empty(K, int); pos[order] = np.arange(K)
        names = R14.kc_names(df, K); unit = R14.groups_of(c, names)
        seen0 = np.isfinite(R14.first_encounter_rank(tr, K))
        if unit is not None and (len(set(unit[seen0])) < 2 or np.mean(unit[seen0] == 'None') > 0.5): unit = None
        M = None
        if c == 'junyi': M = R14.junyi_map(names)
        if c == 'dbe_kt22':
            S = R20.named_graph(f'{ROOT}/data/dbe_kt22_expert.json', names); S = (S + S.T) > 0
            M = np.zeros((K, K), np.float32)
            for i, j in zip(*np.nonzero(np.triu(S, 1))):
                if (pos[i], i) <= (pos[j], j): M[i, j] = 1
                else: M[j, i] = 1
        seen = np.isfinite(R14.first_encounter_rank(tr, K)); Kseen = int(seen.sum())
        m = max(1, math.ceil(G.sum() / max(Kseen, 1)))
        er = erdos_renyi(K, int(G.sum()), seed=2000)
        Fs = first_succession(tr, K, int(G.sum()))
        rec = dict(K=K, K_seen=Kseen, m=m, C_edges=int(sum(max(0, min(m, Kseen - 1 - p)) for p in range(Kseen))),
                   G=shares(G, pos, m, unit, M, Fs), ER=shares(er, pos, m, unit, M, Fs))
        if M is not None:
            rec['M'] = shares(M, pos, m, unit, None); rec['M_edges'] = int(M.sum())
            rec['G_recall_of_M'] = float(((G > 0) & (M > 0)).sum() / max(M.sum(), 1))
        out[f'f{int(frac * 100)}'] = rec
        print(c, frac, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec['G'].items()}), flush=True)
    return out


if __name__ == '__main__':
    res = {c: corpus(c) for c in (sys.argv[1:] or CORP)}
    json.dump(res, open(f'{OUT}/overlap.json', 'w'), indent=1)
