"""Release 39.0.0 (pre-submission review, M2): does the null-graph ladder survive minimal tuning and seed ensembles?
Probe (r13_controls.py, the protocol of the article) on three design corpora (ASSISTments 2009, Algebra 2005, ASSISTments
2017), 10% of the training learners, subsamples 0 and 1, inputs empty / ER / DP / G (transition-built graph).
Tuning: learning rate in {0.001, 0.002, 0.005, 0.01}, chosen separately for every corpus, subsample and input by validation
AUC, so every input, the empty-graph control included, gets the same tuning budget (jobs_r39_m2a.txt).
Ensembles: at the chosen learning rate two more training seeds (--rep 1, 2; jobs_r39_m2b.txt, written by `select`), and
the three seeds' predicted probabilities averaged.
Reported on first attempts: test AUC of every input, untuned (lr 0.002, seed 0) and tuned (chosen lr, seed 0) and
tuned-ensembled (chosen lr, mean of three seeds); ladder steps ER - empty, DP - ER, G - DP, G - empty in each setting,
per unit and as mean over units with a t interval over the six units (corpus x subsample).
Usage: python r39_m2.py select|analyse [gkt]   (gkt: GKT on DBE-KT22, 50%, empty / rewired relations / relations)   Output: results_r39/m2_tuning.json"""
import os, sys, json, numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r39'; LRS = (0.001, 0.002, 0.005, 0.01); SUBS = (0, 1)
GKT = len(sys.argv) > 2 and sys.argv[2] == 'gkt'          # GKT on DBE-KT22 (50%), empty / relations / rewired relations
if GKT: RUNS = f'{ROOT}/runs_r39/gkt_m2'; SUBS = (0,); DATA = ('dbe_kt22',); CONDS = ('gkt_empty', 'gkt_authdp', 'gkt_auth'); F = 50
else: RUNS = f'{ROOT}/runs_r39/m2'; DATA = ('assist09', 'algebra05', 'assist17'); CONDS = ('empty', 'er_emb', 'dp_emb', 'support_emb'); F = 10
tag = lambda d, s, c, lr, rep=0: f'{d}__f{F}__s{s}__{c}' + (f'__rep{rep}' if rep else '') + ('' if lr == 0.002 else f'__lr{lr:g}') + '__steps'


def best_lr(d, s, c):
    v = {}
    for lr in LRS:
        p = f'{RUNS}/{tag(d, s, c, lr)}.json'
        if os.path.exists(p): v[lr] = json.load(open(p))['valid_auc']
    return max(v, key=v.get) if len(v) == len(LRS) else None, v


def first_auc(paths):
    zs = [np.load(p) for p in paths]; p = np.mean([z['p'] for z in zs], 0); y = zs[0]['y']; new = zs[0]['new'].astype(bool)
    for z in zs[1:]: assert (z['y'] == y).all()
    return roc_auc_score(y[new], p[new])


if sys.argv[1] == 'select':
    J = []
    for d in DATA:
        for s in SUBS:
            for c in CONDS:
                lr, _ = best_lr(d, s, c); assert lr is not None, (d, s, c)
                for rep in (1, 2): J.append(f'r32_gkt.py --data {d} --frac 0.5 --sub {s} --cond {c} --rep {rep} --lr {lr} --out runs_r39/gkt_m2' if GKT else f'r13_controls.py --data {d} --frac 0.1 --sub {s} --cond {c} --rep {rep} --lr {lr} --out runs_r39/m2')
    open(f'{ROOT}/jobs_r39_' + ('g2b' if GKT else 'm2b') + '.txt', 'w').write('\n'.join(J) + '\n'); print(len(J), 'jobs')
else:
    units = {}; LAD = {'DP - empty': ('gkt_authdp', 'gkt_empty'), 'G - DP (edge term)': ('gkt_auth', 'gkt_authdp'), 'G - empty (total)': ('gkt_auth', 'gkt_empty')} if GKT else {'ER - empty': ('er_emb', 'empty'), 'DP - ER': ('dp_emb', 'er_emb'), 'G - DP (edge term)': ('support_emb', 'dp_emb'), 'G - empty (total)': ('support_emb', 'empty')}
    for d in DATA:
        for s in SUBS:
            U = {'lr': {}, 'valid': {}, 'auc': {'untuned': {}, 'tuned': {}, 'tuned_ensemble': {}}}
            for c in CONDS:
                lr, v = best_lr(d, s, c); U['lr'][c] = lr; U['valid'][c] = v
                U['auc']['untuned'][c] = first_auc([f'{RUNS}/{tag(d, s, c, 0.002)}_pred.npz'])
                U['auc']['tuned'][c] = first_auc([f'{RUNS}/{tag(d, s, c, lr)}_pred.npz'])
                ens = [f'{RUNS}/{tag(d, s, c, lr, r)}_pred.npz' for r in (0, 1, 2)]
                U['auc']['tuned_ensemble'][c] = first_auc(ens) if all(os.path.exists(p) for p in ens) else None
            U['ladder'] = {k: {st: (None if U['auc'][st][a] is None else U['auc'][st][a] - U['auc'][st][b]) for st in U['auc']} for k, (a, b) in LAD.items()}
            units[f'{d}|s{s}'] = U
    summ = {}
    for st in ('untuned', 'tuned', 'tuned_ensemble'):
        summ[st] = {}
        for k in LAD:
            x = np.array([u['ladder'][k][st] for u in units.values() if u['ladder'][k][st] is not None])
            if len(x) < 2: continue
            m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            summ[st][k] = dict(mean=float(m), lo=float(m - h), hi=float(m + h), n=len(x), positive=int((x > 0).sum()))
        summ[st]['control_auc_mean'] = float(np.mean([u['auc'][st][CONDS[0]] for u in units.values() if u['auc'][st]['empty'] is not None]))
    gain = [u['auc']['tuned'][CONDS[0]] - u['auc']['untuned'][CONDS[0]] for u in units.values()]
    summ['tuning_gain_of_control'] = dict(mean=float(np.mean(gain)), min=float(np.min(gain)), max=float(np.max(gain)))
    json.dump(dict(units=units, summary=summ), open(f'{OUT}/' + ('m2_tuning_gkt.json' if GKT else 'm2_tuning.json'), 'w'), indent=1)
    for st in summ: print(st, json.dumps(summ[st]))
    for k, u in units.items(): print(k, u['lr'])
