"""Release 21: NG-Select, null-graph-calibrated edge selection for graph-based knowledge tracing.

Problem.  Given learner logs and a candidate concept graph G (authored, mined from transitions, or generated), keep the
edges A->B for which the logs carry evidence that mastering A goes with success on B BEYOND what an edge into B from a
KC of the same out-degree would show.  The reference is the degree-preserving null graph: an edge earns its place only
if it beats the edges that rewiring G puts into the same target B.

Edge statistic T(A,B) (training learners only).  At every attempt at B, with the learner stratified by running accuracy
(10 bins) and by the number of earlier attempts (4 bins), T is the Mantel-Haenszel-weighted difference in success on B
between attempts made with A mastered (successes on A at least failures on A so far) and all other attempts:
    T(A,B) = sum_s w_s (ybar_{s,A+} - ybar_{s,A-}) / sum_s w_s,   w_s = n_{s,A+} n_{s,A-} / n_s.
Null.  R degree-preserving rewirings of G (in- and out-degrees kept, so every target B keeps its in-degree); the p-value of
A->B is the share of null edges into B whose T is at least T(A,B).  Edges are kept at a Benjamini-Hochberg FDR of q.
Usage: python r35_ngselect.py  (runs every experiment of edge recovery and writes results_r35/)"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load, transition_support, rewire
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r35'; os.makedirs(OUT, exist_ok=True)


def edge_stats(tr, K, nb_acc=10, nb_vol=4, vol_edges=(3, 10, 30), first_only=False):
    """Return T (K x K, nan where undefined) and the effective sample size W (sum of MH weights).
    Every attempt at B counts (first_only=False), stratified by the learner's running accuracy (nb_acc bins) and number
    of earlier attempts (nb_vol bins); A counts as mastered when the learner's successes on A so far are at least
    their failures on A (and A has been attempted)."""
    S = nb_acc * nb_vol
    n = np.zeros((S, K)); y = np.zeros((S, K)); nA = np.zeros((S, K, K)); yA = np.zeros((S, K, K))
    for _, g in tr.groupby('user', sort=False):
        q = g.kc.values; r = g.correct.values.astype(int)
        sk = np.zeros(K); fk = np.zeros(K); seen = np.zeros(K, bool); ok = 0; tot = 0
        for k, c in zip(q, r):
            if not (first_only and seen[k]):
                acc = (ok + 1) / (tot + 2); s = min(nb_acc - 1, int(acc * nb_acc)) * nb_vol + int(np.searchsorted(vol_edges, tot, 'right'))
                n[s, k] += 1; y[s, k] += c
                m = (sk + fk > 0) & (sk >= fk); m[k] = False
                if m.any(): nA[s, m, k] += 1; yA[s, m, k] += c
                seen[k] = True
            sk[k] += c; fk[k] += 1 - c; ok += c; tot += 1
    n1 = nA; y1 = yA; n0 = n[:, None, :] - nA; y0 = y[:, None, :] - yA
    w = np.where((n1 > 0) & (n0 > 0), n1 * n0 / np.maximum(n[:, None, :], 1), 0.0)
    d = np.where(w > 0, y1 / np.maximum(n1, 1) - y0 / np.maximum(n0, 1), 0.0)
    W = w.sum(0); T = np.where(W > 0, (w * d).sum(0) / np.maximum(W, 1e-12), np.nan)
    np.fill_diagonal(T, np.nan); return T, W


def residualize(T):
    """Double-centre T over testable pairs: R(A,B) = T(A,B) - mean_B' T(A,B') - mean_A' T(A',B) + mean T. This removes what
    A predicts for every target (a hub or root effect) and what every source predicts for B, leaving the pair-specific part."""
    off = ~np.eye(len(T), dtype=bool) & ~np.isnan(T); Tm = np.where(off, T, np.nan)
    return Tm - np.nanmean(Tm, 1, keepdims=True) - np.nanmean(Tm, 0, keepdims=True) + np.nanmean(Tm)


def ng_select(G, T, W, R=200, q=0.10, min_w=5.0, seed=0, return_null=False):
    """NG-Select. Returns the selected subgraph and the p-value of every testable candidate edge. The null distribution is
    the residualized statistic of the edges of R degree-preserving rewirings of G (pooled over targets)."""
    K = len(G); Rz = residualize(T); ok = (W >= min_w) & ~np.isnan(Rz)
    null = []
    for r in range(R):
        H = rewire(G, seed=seed + r)[0] > 0; null.append(Rz[H & ok])
    null = np.sort(np.concatenate(null)) if null else np.array([])
    p = np.full((K, K), np.nan); E = (G > 0) & ok
    if len(null): p[E] = (1 + len(null) - np.searchsorted(null, Rz[E], 'left')) / (1 + len(null))
    pv = p[~np.isnan(p)]; sel = np.zeros_like(G, dtype=np.float32)
    if len(pv):
        o = np.sort(pv); m = len(o); okk = o <= q * np.arange(1, m + 1) / m
        if okk.any(): sel = ((p <= o[np.nonzero(okk)[0].max()]) & ~np.isnan(p)).astype(np.float32)
    return (sel, p, null) if return_null else (sel, p)


def topk(score, G, k):
    s = np.where(G > 0, score, -np.inf); s = np.where(np.isnan(s), -np.inf, s); idx = np.argsort(s, axis=None)[::-1][:k]
    out = np.zeros_like(G); out.flat[idx] = 1; return out * (G > 0)


def prf(S, truth):
    tp = float((S * truth).sum()); ns = float(S.sum()); nt = float(truth.sum())
    pr = tp / ns if ns else np.nan; rc = tp / nt if nt else np.nan
    return dict(selected=int(ns), tp=int(tp), precision=pr, recall=rc, f1=(2 * pr * rc / (pr + rc)) if ns and tp else 0.0)


def graph_level(G, T, W, R=500, min_w=5.0, seed=0):
    """Graph-level null test: mean residualized statistic over the testable edges of G against the same mean over R
    degree-preserving rewirings. Returns the observed mean, the null mean and SD, z and the one-sided p (G above null)."""
    Rz = residualize(T); ok = (W >= min_w) & ~np.isnan(Rz)
    obs = float(np.mean(Rz[(G > 0) & ok])) if ((G > 0) & ok).any() else np.nan
    nv = []
    for r in range(R):
        H = rewire(G, seed=seed + r)[0] > 0; m = H & ok
        if m.any(): nv.append(float(np.mean(Rz[m])))
    nv = np.asarray(nv); sd = float(nv.std(ddof=1))
    return dict(edges=int(G.sum()), testable=int(((G > 0) & ok).sum()), observed=obs, null_mean=float(nv.mean()), null_sd=sd,
                z=float((obs - nv.mean()) / sd) if sd > 0 else None, p_one_sided=float((1 + (nv >= obs).sum()) / (1 + len(nv))))
