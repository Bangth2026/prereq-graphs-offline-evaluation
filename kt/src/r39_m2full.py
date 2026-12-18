"""Release 39.x (pre-submission review, M2 in full): the null-graph ladder under a pyKT-style hyperparameter search.
Probe of the article (r13_controls.py, FKGKT3), three design corpora at 10% of the training learners, subsamples 0 and 1,
inputs empty / ER / DP / G. Search space after pyKT (Liu et al. 2022): learning rate {1e-3, 2e-3, 5e-3} x embedding
size {64, 256} x dropout {0.05, 0.1, 0.3, 0.5} = 24 configurations, the same for every input, the empty-graph control
included; the configuration is chosen by validation AUC for every corpus, subsample and input, then two more training
seeds are run at it and the three seeds' predictions averaged. Written to run on a Kaggle or Colab CPU session.
Usage: python r39_m2full.py run SHARD WORKERS     (SHARD 0..5 = corpus x subsample; grid, select, seeds)
       python r39_m2full.py one --d D --drop P <r13_controls arguments>
       python r39_m2full.py analyse DIR [DIR ...]   (merged runs; writes results_r39/m2_full.json)"""
import os, sys, json, itertools, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt')
DATA = ('assist09', 'algebra05', 'assist17'); SUBS = (0, 1); CONDS = ('empty', 'er_emb', 'dp_emb', 'support_emb')
GRID = [dict(lr=lr, d=d, drop=p) for lr, d, p in itertools.product((1e-3, 2e-3, 5e-3), (64, 256), (0.05, 0.1, 0.3, 0.5))]
cfg_name = lambda g: f"lr{g['lr']:g}_d{g['d']}_p{g['drop']:g}"
tag = lambda d, s, c, rep, lr: f'{d}__f10__s{s}__{c}' + (f'__rep{rep}' if rep else '') + ('' if abs(lr - 2e-3) < 1e-12 else f'__lr{lr:g}') + '__steps'


def one(argv):
    i = argv.index('--d'); d = int(argv[i + 1]); del argv[i:i + 2]
    i = argv.index('--drop'); p = float(argv[i + 1]); del argv[i:i + 2]
    import torch; torch.set_num_threads(1)
    import r13_controls as R, r5_controls as R5
    base = R5.FKGKT3
    class F3(base):
        def __init__(s, K, A, recency=False, d_=None, drop_=None, **kw): super().__init__(K, A, recency=recency, d=d, drop=p)
    R.FKGKT3 = F3; R.main(argv)


def jobs_grid(d, s, out):
    for g in GRID:
        for c in CONDS:
            yield ['one', '--d', str(g['d']), '--drop', str(g['drop']), '--data', d, '--frac', '0.1', '--sub', str(s), '--cond', c, '--lr', str(g['lr']), '--out', f'{out}/{cfg_name(g)}']


def best(d, s, c, out):
    v = {}
    for g in GRID:
        p = f"{out}/{cfg_name(g)}/{tag(d, s, c, 0, g['lr'])}.json"
        if os.path.exists(p): v[cfg_name(g)] = (json.load(open(p))['valid_auc'], g)
    return max(v.values(), key=lambda x: x[0])[1] if v else None, len(v)


def pool(jobs, W):
    env = {**os.environ, 'KT_ROOT': ROOT, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONIOENCODING': 'utf-8'}
    run, todo, n = [], list(jobs), len(jobs); t0 = time.time()
    while todo or run:
        while todo and len(run) < W: run.append(subprocess.Popen([sys.executable, os.path.abspath(__file__)] + todo.pop(0), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        time.sleep(2); left = [p for p in run if p.poll() is None]
        if len(left) < len(run): print(f'{n - len(todo) - len(left)}/{n} done, {(time.time() - t0) / 60:.0f} min', flush=True)
        run = left


def run_shard(k, W):
    d, s = DATA[k // 2], SUBS[k % 2]; out = f'{ROOT}/runs_m2full'
    pool(list(jobs_grid(d, s, out)), W)
    ens = []
    for c in CONDS:
        g, n = best(d, s, c, out); print(d, s, c, 'chosen', g, f'({n} of {len(GRID)} configurations ran)', flush=True)
        for rep in (1, 2): ens.append(['one', '--d', str(g['d']), '--drop', str(g['drop']), '--data', d, '--frac', '0.1', '--sub', str(s), '--cond', c, '--rep', str(rep), '--lr', str(g['lr']), '--out', f'{out}/{cfg_name(g)}'])
    pool(ens, W)


def analyse(dirs):
    import numpy as np
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    def first(paths):
        P = [np.load(p.replace('.json', '_pred.npz')) for p in paths]
        y, f = P[0]['y'], P[0]['new'].astype(bool); pr = np.mean([x['p'] for x in P], 0)
        return float(roc_auc_score(y[f], pr[f]))
    LAD = {'ER - empty': ('er_emb', 'empty'), 'DP - ER': ('dp_emb', 'er_emb'), 'G - DP (edge term)': ('support_emb', 'dp_emb'), 'G - empty (total)': ('support_emb', 'empty')}
    units = {}
    for d in DATA:
        for s in SUBS:
            for D in dirs:
                g0 = best(d, s, 'empty', D)[0]
                if g0: break
            else: continue
            auc = {'tuned': {}, 'tuned_ensemble': {}}; chosen = {}
            for c in CONDS:
                g, n = best(d, s, c, D); chosen[c] = dict(g, n_configs=n); b = f"{D}/{cfg_name(g)}/"
                ps = [b + tag(d, s, c, r, g['lr']) + '.json' for r in (0, 1, 2)]
                auc['tuned'][c] = first(ps[:1]); auc['tuned_ensemble'][c] = first([p for p in ps if os.path.exists(p)])
            units[f'{d}|s{s}'] = dict(auc=auc, chosen=chosen, ladder={k: {st: auc[st][a] - auc[st][b] for st in auc} for k, (a, b) in LAD.items()})
    summ = {}
    for st in ('tuned', 'tuned_ensemble'):
        summ[st] = {}
        for k in LAD:
            x = np.array([u['ladder'][k][st] for u in units.values()]); m = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            summ[st][k] = dict(mean=float(m), lo=float(m - h), hi=float(m + h), n=len(x), positive=int((x > 0).sum()))
        print(st, json.dumps(summ[st]))
    os.makedirs(f'{ROOT}/results_r39', exist_ok=True)
    json.dump(dict(grid=GRID, units=units, summary=summ), open(f'{ROOT}/results_r39/m2_full.json', 'w'), indent=1)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'one': one(a[1:])
    elif a[0] == 'run': run_shard(int(a[1]), int(a[2]))
    elif a[0] == 'analyse': analyse(a[1:])
