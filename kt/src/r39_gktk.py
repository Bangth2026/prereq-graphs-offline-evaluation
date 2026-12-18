"""Release 39.x (pre-submission review, M2 for a published graph-based tracer): GKT on DBE-KT22 (50% of the training
learners, subsample 0) under minimal tuning, written to run in one Kaggle CPU session per input.
For one input (gkt_empty, gkt_authdp or gkt_auth): learning rates {0.001, 0.002, 0.005, 0.01} in parallel, the rate with
the best validation AUC chosen, then two more training seeds at it (--rep 1, 2), so every input gets the same budget.
Usage: python r39_gktk.py run COND [WORKERS]      (outputs under runs_gktk/)
       python r39_gktk.py analyse DIR             (first-attempt AUC ladder: untuned lr 0.002 seed 0, tuned, tuned 3-seed)"""
import os, sys, json, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get('KT_ROOT', '/home/claude/kt')
LRS = (0.001, 0.002, 0.005, 0.01); CONDS = ('gkt_empty', 'gkt_authdp', 'gkt_auth')
tag = lambda c, lr, rep=0: f'dbe_kt22__f50__s0__{c}' + (f'__rep{rep}' if rep else '') + ('' if lr == 0.002 else f'__lr{lr:g}') + '__steps'


def pool(jobs, W):
    env = {**os.environ, 'KT_ROOT': ROOT, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONIOENCODING': 'utf-8'}
    run, todo, t0 = [], list(jobs), time.time()
    while todo or run:
        while todo and len(run) < W:
            j = todo.pop(0); run.append(subprocess.Popen([sys.executable, f'{HERE}/r32_gkt.py'] + j, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        time.sleep(5); left = [p for p in run if p.poll() is None]
        if len(left) < len(run): print(f'{len(jobs) - len(todo) - len(left)}/{len(jobs)} done, {(time.time() - t0) / 60:.0f} min', flush=True)
        run = left


def best(c, out):
    v = {lr: json.load(open(f'{out}/{tag(c, lr)}.json'))['valid_auc'] for lr in LRS if os.path.exists(f'{out}/{tag(c, lr)}.json')}
    return max(v, key=v.get), v


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        c = sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 4; out = f'{ROOT}/runs_gktk'
        base = ['--data', 'dbe_kt22', '--frac', '0.5', '--sub', '0', '--cond', c, '--out', out]
        pool([base + ['--lr', str(lr)] for lr in LRS], W)
        lr, v = best(c, out); print(c, 'validation AUC by rate', v, 'chosen', lr, flush=True)
        pool([base + ['--lr', str(lr), '--rep', str(r)] for r in (1, 2)], W)
    else:
        import numpy as np
        from sklearn.metrics import roc_auc_score
        out = sys.argv[2]
        def fa(ps):
            zs = [np.load(p.replace('.json', '_pred.npz')) for p in ps]; n = zs[0]['new'].astype(bool)
            return float(roc_auc_score(zs[0]['y'][n], np.mean([z['p'] for z in zs], 0)[n]))
        A = {}
        for c in CONDS:
            lr, v = best(c, out)
            A[c] = dict(chosen=lr, valid=v, untuned=fa([f'{out}/{tag(c, 0.002)}.json']), tuned=fa([f'{out}/{tag(c, lr)}.json']),
                        tuned_ensemble=fa([f'{out}/{tag(c, lr, r)}.json' for r in (0, 1, 2)]))
        LAD = {'DP - empty': ('gkt_authdp', 'gkt_empty'), 'G - DP (edge term)': ('gkt_auth', 'gkt_authdp'), 'G - empty (total)': ('gkt_auth', 'gkt_empty')}
        res = dict(inputs=A, ladder={k: {s: A[a][s] - A[b][s] for s in ('untuned', 'tuned', 'tuned_ensemble')} for k, (a, b) in LAD.items()})
        print(json.dumps(res, indent=1)); json.dump(res, open(f'{ROOT}/results_r39/gkt_kaggle.json', 'w'), indent=1)
