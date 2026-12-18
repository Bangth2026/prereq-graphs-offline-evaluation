"""Release 13.0.0: analyses of the new runs (reviewer report on V1, M3, M4, M7).

1. cmpc        Corpus-matched positive controls: the edge term of the true graph, pooled and within KC, with t intervals
               over subsamples, for CMPC-1 on Junyi (alpha = 0, 2.27 now with ten subsamples, 6), CMPC-2 on Junyi (threshold
               form, calibrated; alpha = 0 and alpha_strong) and CMPC-2 on DBE-KT22 at 50% of the training learners
               (threshold alpha = 0 and alpha_strong; linear at the largest alpha). Paired (same subsample) differences
               strong - alpha 0. Calibration statistics of every generated corpus.
2. anchored    The anchored probe on Junyi (10%, subsamples 0-4): its first-attempt AUC against the PFA reference alone and
               against the probe; the ladder terms (G - empty, map - empty, G - DP(G), map - DP(map)) in the anchored probe
               and in the probe on the same subsamples; within-KC terms.
Outputs: results_r27/cmpc2.json, results_r27/anchored.json
"""
import os, sys, glob, json, numpy as np
from scipy.stats import t as tdist
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r27'


def wkc(path):
    z = np.load(path); m = z['new'].astype(bool); p, y, k = z['p'][m], z['y'][m], z['kc'][m]
    num = 0.0; den = 0
    for kk in np.unique(k):
        s = k == kk
        if 0 < y[s].sum() < s.sum(): num += roc_auc_score(y[s], p[s]) * s.sum(); den += s.sum()
    return num / den, float(roc_auc_score(y, p))


def tint(v):
    v = np.asarray(v, float); n = len(v)
    if n < 2: return dict(mean=float(v.mean()) if n else None, n=n)
    se = v.std(ddof=1) / np.sqrt(n); q = tdist.ppf(0.975, n - 1)
    return dict(mean=float(v.mean()), lo=float(v.mean() - q * se), hi=float(v.mean() + q * se), n=n, pos=int((v > 0).sum()))


def edge(d, w, frac, a, b, subs):
    per = {}
    for s in subs:
        pa = f'{d}/{w}__f{frac}__s{s}__{a}__steps_pred.npz'; pb = f'{d}/{w}__f{frac}__s{s}__{b}__steps_pred.npz'
        if os.path.exists(pa) and os.path.exists(pb):
            wa, qa = wkc(pa); wb, qb = wkc(pb); per[s] = (qa - qb, wa - wb)
    return per


def summ(per):
    return dict(pooled=tint([v[0] for v in per.values()]), within_kc=tint([v[1] for v in per.values()]), subs=sorted(per))


def paired(p1, p0):
    s = sorted(set(p1) & set(p0))
    return dict(pooled=tint([p1[x][0] - p0[x][0] for x in s]), within_kc=tint([p1[x][1] - p0[x][1] for x in s]), n=len(s))


def cmpc():
    res = {}; R26 = f'{REPO}/runs_r26/cmpc'; R27 = f'{REPO}/runs_r27/cmpc2'
    P = {}
    for w in ('junyi_cmpc_a0', 'junyi_cmpc_a2p27', 'junyi_cmpc_a6'):
        P[w] = edge(R26, w, 10, 'map_emb', 'map_dp_emb', range(10)); res[w] = summ(P[w])
    for w in sorted({os.path.basename(p).split('__')[0] for p in glob.glob(f'{R27}/*.json')}):
        frac = 50 if w.startswith('dbe') else 10
        a, b = ('map_emb', 'map_dp_emb') if w.startswith('junyi') else ('true_emb', 'true_dp_emb')
        P[w] = edge(R27, w, frac, a, b, range(10)); res[w] = summ(P[w])
        if w.startswith('dbe'):   # total gain of the true graph and of its rewiring over the empty graph
            res[w]['true - empty'] = summ(edge(R27, w, frac, 'true_emb', 'empty', range(10)))
            res[w]['dp - empty'] = summ(edge(R27, w, frac, 'true_dp_emb', 'empty', range(10)))
        else:
            res[w]['map - empty'] = summ(edge(R27, w, frac, 'map_emb', 'empty', range(10)))
    pairs = {'junyi CMPC-1 a6 - a0': ('junyi_cmpc_a6', 'junyi_cmpc_a0'), 'junyi CMPC-1 a2.27 - a0': ('junyi_cmpc_a2p27', 'junyi_cmpc_a0')}
    st = [w for w in P if w.startswith('junyi_c2t_') and w != 'junyi_c2t_a0']
    if st: pairs['junyi CMPC-2 strong - a0'] = (st[-1], 'junyi_c2t_a0')
    dst = [w for w in P if w.startswith('dbe_kt22_c2t_') and w != 'dbe_kt22_c2t_a0']
    if dst: pairs['DBE CMPC-2 strong - a0'] = (dst[-1], 'dbe_kt22_c2t_a0')
    if 'dbe_kt22_c2l_a12' in P and 'dbe_kt22_c2t_a0' in P: pairs['DBE CMPC-2 linear a12 - a0'] = ('dbe_kt22_c2l_a12', 'dbe_kt22_c2t_a0')
    res['paired'] = {k: paired(P[a], P[b]) for k, (a, b) in pairs.items() if a in P and b in P}
    cal = {}
    for f in glob.glob(f'{OUT}/cmpc2_*.json'):
        d = json.load(open(f)); cal[os.path.basename(f)[:-5]] = {k: v for k, v in d.items() if k in ('real', 'alpha_match', 'alpha_strong', 'K', 'edges') or k.startswith(('junyi_c2', 'dbe_kt22_c2'))}
    cal['cmpc1_junyi'] = json.load(open(f'{REPO}/results_r26/cmpc_corpora.json'))
    res['calibration'] = cal
    json.dump(res, open(f'{OUT}/cmpc2.json', 'w'), indent=1)
    for k, v in res.items():
        if k in ('calibration',): continue
        print(k, json.dumps(v)[:400])


def find_run(tag):
    for p in sorted(glob.glob(f'{REPO}/runs_r*/{tag}.json')):
        if os.path.exists(p.replace('.json', '_pred.npz')): return p.replace('.json', '_pred.npz')
    return None


def anchored():
    import pandas as pd
    from r5_controls import load
    from r27_controls import fit_reference, Anchored, RefOnly
    from train import seqs, batches
    import torch
    res = {'per_sub': {}}; A = f'{REPO}/runs_r27/anc'
    lad = {'G - empty': ('support_emb', 'empty'), 'map - empty': ('map_emb', 'empty'), 'G - DP(G)': ('support_emb', 'dp_emb'),
           'map - DP(map)': ('map_emb', 'map_dp_emb'), 'map - G': ('map_emb', 'support_emb'), 'DP(G) - empty': ('dp_emb', 'empty')}
    T = {k: {'anchored': [], 'probe': []} for k in lad}; lev = {'anchored_empty': [], 'probe_empty': [], 'reference': []}
    for s in range(5):
        pa = {c: f'{A}/junyi__f10__s{s}__anc_{c}__steps_pred.npz' for c in ('empty', 'support_emb', 'dp_emb', 'map_emb', 'map_dp_emb')}
        pp = {c: find_run(f'junyi__f10__s{s}__{c}__steps') for c in pa}
        if not all(os.path.exists(p) for p in pa.values()): continue
        W = {('anchored', c): wkc(p) for c, p in pa.items()}; W.update({('probe', c): wkc(p) for c, p in pp.items() if p})
        for k, (a, b) in lad.items():
            for fam in ('anchored', 'probe'):
                if (fam, a) in W and (fam, b) in W: T[k][fam].append((W[(fam, a)][1] - W[(fam, b)][1], W[(fam, a)][0] - W[(fam, b)][0]))
        lev['anchored_empty'].append(W[('anchored', 'empty')][1]); lev['probe_empty'].append(W[('probe', 'empty')][1])
        # the reference alone on the same test predictions
        df = load('junyi', 0.1, s); K = int(df.kc.max()) + 1; ref = fit_reference(df, K)
        m = RefOnly(Anchored(torch.nn.Identity(), ref, K)); sq, sr, _ = seqs(df, K, 'test'); P = []; Y = []; NEW = []
        z = np.load(pa['empty'])
        with torch.no_grad():
            for j, qa, ra, qn, y in batches(sq, sr, 128, False, None):
                p = torch.sigmoid(m(qa, ra, qn)); mk = (qn < K).numpy(); P.append(p.numpy()[mk]); Y.append(y.numpy()[mk])
        P = np.concatenate(P); Y = np.concatenate(Y); assert len(P) == len(z['p']) and (Y == z['y']).all()
        new = z['new'].astype(bool); lev['reference'].append(float(roc_auc_score(Y[new], P[new])))
        res['per_sub'][s] = dict(reference_first=lev['reference'][-1], anchored_empty_first=lev['anchored_empty'][-1], probe_empty_first=lev['probe_empty'][-1])
        print(s, res['per_sub'][s], flush=True)
    res['levels'] = {k: tint(v) for k, v in lev.items()}
    res['terms'] = {k: {fam: dict(pooled=tint([x[0] for x in v[fam]]), within_kc=tint([x[1] for x in v[fam]])) for fam in v} for k, v in T.items()}
    json.dump(res, open(f'{OUT}/anchored.json', 'w'), indent=1)
    for k, v in res['terms'].items(): print(k, {f: (round(x['pooled']['mean'], 4), round(x['pooled'].get('lo', 0), 4), round(x['pooled'].get('hi', 0), 4)) for f, x in v.items() if x['pooled']['n']})
    print(res['levels'])


if __name__ == '__main__':
    for f in (sys.argv[1:] or ('cmpc', 'anchored')): globals()[f]()
