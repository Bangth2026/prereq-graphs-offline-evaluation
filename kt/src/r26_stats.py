"""Release 12.0.0: analyses without training for the reviewer report on V8 (M7, M8, minor 6, minor 7, minor 8).

1. absolute.json (M8)  absolute AUC of the empty-graph control per corpus, at 10% (mean over the units of the primary
   design, update budget) and at 100% (update budget, seed 0), first attempts and all predictions; the same for the
   support graph; simpleKT-E without graph at 10%; the KC-rate and logistic (PFA-style) references on first attempts
   (results_r19/baselines.json); DKT, SAKT and AKT of the first release (epoch budget, results/runs) at 10% and 100%.
2. small.json (M7)  the primary estimates (total G - empty and edge term G - DP(G) at entry point (E), first attempts and
   all predictions) on all ten corpora, without the four small corpora, and on the four small corpora alone; edges of
   the 10% graphs per corpus (median over the units).
3. mixed_t.json (minor 7)  the mixed-model intervals with t quantiles on (corpora - 1) degrees of freedom instead of
   normal quantiles, for the terms of results_r24/stats_r24.json, and whether the TOST verdict at 0.003 changes.
4. seeds100.json (minor 6)  the seed means of the 100% gain to four decimals with the per-corpus values.
Output: results_r26/<name>.json
"""
import os, sys, json, glob, collections, numpy as np, pandas as pd
from scipy.stats import t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r14_common as C
from r22_stats import CORP, SMALL, U32
from r24_stats import intervals
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r26'; os.makedirs(OUT, exist_ok=True)
jl = lambda p: json.load(open(p))


def absolute():
    ARCH, N13, REF = C.reference_runs(); L = C.ladder_runs(); R = dict(REF); R.update({k: v for k, v in L.items() if k not in R})
    out = {}
    base = jl(f'{REPO}/results_r19/baselines.json')
    R100 = {}
    for p in glob.glob(f'{REPO}/runs_r13/*__f100__*.json') + glob.glob(f'{REPO}/runs_r14/*__f100__*.json'):
        d = jl(p)
        if d.get('budget') == 'steps' and d.get('rep', 0) == 0: R100[(d['data'], d['cond'])] = d
    skt = {}
    for p in glob.glob(f'{REPO}/runs_r25/skt/*__f10__*skt_empty__steps.json'):
        d = jl(p); skt.setdefault(d['data'], []).append((d['test_auc_first'], d['test_auc']))
    old = collections.defaultdict(list)
    for p in glob.glob(f'{REPO}/results/runs/*.json'):
        n = os.path.basename(p); parts = n.split('__'); data, model = parts[0], parts[1]
        if model not in ('dkt', 'sakt', 'akt') or '__none__' not in n: continue
        frac = '10' if '_f10' in data else ('100' if '_f' not in data else None)
        if frac is None: continue
        d = jl(p); old[(data.split('_f')[0], model, frac)].append((d.get('test_auc_newkc'), d['test_auc']))
    for c in CORP:
        e = {}
        for cond in ('empty', 'support_emb'):
            v = [R[(c, 0.1, s, cond, 0, 0.002)][0] for cc, s in U32 if cc == c and (c, 0.1, s, cond, 0, 0.002) in R]
            e[f'{cond}_10'] = dict(first=float(np.mean([x['test_auc_first'] for x in v])), all=float(np.mean([x['test_auc'] for x in v])), units=len(v))
        for cond in ('empty', 'support'):
            if (c, cond) in R100: e[f'{cond}_100'] = dict(first=R100[(c, cond)]['test_auc_first'], all=R100[(c, cond)]['test_auc'])
        b = [x for x in base if x['data'] == c]
        if b:
            e['kc_rate_first_pooled_10'] = float(np.mean([x['kc_rate']['pooled'] for x in b]))
            e['pfa_first_pooled_10'] = float(np.mean([x['pfa']['pooled'] for x in b]))
            e['pfa_all_10'] = float(np.mean([x['pfa_all'] for x in b]))
            e['empty_first_within_kc_10'] = float(np.mean([x['empty']['within_kc'] for x in b]))
        if c in skt: e['simplekt_e_empty_10'] = dict(first=float(np.mean([a for a, _ in skt[c]])), all=float(np.mean([b_ for _, b_ in skt[c]])))
        for (cc, model, frac), v in old.items():
            if cc == c: e[f'{model}_{frac}_release2'] = dict(first=float(np.mean([a for a, _ in v if a is not None])) if any(a is not None for a, _ in v) else None,
                                                            all=float(np.mean([b_ for _, b_ in v])), runs=len(v))
        out[c] = e
    json.dump(out, open(f'{OUT}/absolute.json', 'w'), indent=1)
    for c, e in out.items():
        print(c, {k: (round(v['first'], 3) if isinstance(v, dict) and v.get('first') else (round(v, 3) if isinstance(v, float) else None)) for k, v in e.items()})


def small():
    ARCH, N13, REF = C.reference_runs(); L = C.ladder_runs(); R = dict(REF); R.update({k: v for k, v in L.items() if k not in R})
    out = {}
    for name, a, b in (('total', 'support_emb', 'empty'), ('edges', 'support_emb', 'dp_emb')):
        for col in ('test_auc_first', 'test_auc'):
            for sel, units in (('all10', U32), ('without_small', [u for u in U32 if u[0] not in SMALL]), ('small_only', [u for u in U32 if u[0] in SMALL])):
                rows = C.pairs(R, units, a, b, col=col); df = pd.DataFrame(rows); cm = df.groupby('data').d.mean(); n = len(cm)
                se = cm.std(ddof=1) / np.sqrt(n); q = tdist.ppf(0.975, n - 1)
                out[f'{name}|{col}|{sel}'] = dict(mean=float(cm.mean()), lo=float(cm.mean() - q * se), hi=float(cm.mean() + q * se),
                                                  pos=int((cm > 0).sum()), corpora=n, units=len(df))
                print(name, col, sel, round(cm.mean(), 4), round(cm.mean() - q * se, 4), round(cm.mean() + q * se, 4), int((cm > 0).sum()), n)
    edges = {}
    for c in CORP:
        v = [R[(c, 0.1, s, 'support_emb', 0, 0.002)][0]['edges'] for cc, s in U32 if cc == c and (c, 0.1, s, 'support_emb', 0, 0.002) in R]
        tr = [R[(c, 0.1, s, 'support_emb', 0, 0.002)][0].get('n_train_learners') for cc, s in U32 if cc == c and (c, 0.1, s, 'support_emb', 0, 0.002) in R]
        edges[c] = dict(median_edges=float(np.median(v)), min=int(min(v)), max=int(max(v)), train_learners=tr[0] if tr else None)
    out['edges_10'] = edges; print(edges)
    json.dump(out, open(f'{OUT}/small.json', 'w'), indent=1)


def mixed_t():
    S = jl(f'{REPO}/results_r24/stats_r24.json'); out = {}
    for k, v in S.items():
        if not isinstance(v, dict) or 'intervals' not in v: continue
        mx = v['intervals']['mixed']; n = v['corpora']; est = mx['est']
        se = (mx['ci95'][1] - mx['ci95'][0]) / (2 * 1.959963984540054)
        q95, q90 = tdist.ppf(0.975, n - 1), tdist.ppf(0.95, n - 1)
        ci95 = [est - q95 * se, est + q95 * se]; ci90 = [est - q90 * se, est + q90 * se]
        others = [v['intervals'][m]['ci90'] for m in ('t', 'boot')] + [ci90]
        out[k] = dict(est=est, ci95_normal=mx['ci95'], ci95_t=ci95, ci90_t=ci90,
                      tost003_all_with_t=all(lo > -0.003 and hi < 0.003 for lo, hi in others),
                      tost003_all_normal=v['tost']['0.003']['all'], max_upper95_with_t=max(ci95[1], v['intervals']['t']['ci95'][1], v['intervals']['boot']['ci95'][1]))
    json.dump(out, open(f'{OUT}/mixed_t.json', 'w'), indent=1)
    for k in out:
        if 'edges' in k or 'total' in k: print(k, [round(x, 4) for x in out[k]['ci95_t']], out[k]['tost003_all_with_t'], out[k]['tost003_all_normal'])


def seeds100():
    d = jl(f'{REPO}/results_r25/curve100_r25.json')
    out = {col: dict(seed_means={k: round(v, 4) for k, v in d[col]['seed_means'].items()}, mean=round(d[col]['mean'], 4),
                     ci=[round(x, 4) for x in d[col]['ci']], per_corpus=[round(x, 4) for x in d[col]['values']]) for col in d}
    json.dump(out, open(f'{OUT}/seeds100.json', 'w'), indent=1); print(out)


if __name__ == '__main__':
    for f in (sys.argv[1:] or ('absolute', 'small', 'mixed_t', 'seeds100')): globals()[f]()
