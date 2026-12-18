"""Null-graph audit of a knowledge-tracing graph, for any interaction log (release 39.0.0).

Asks of one graph and one log the question of Section 4.1 of the manuscript: how much of what the graph adds to
first-attempt prediction would a random graph of the same size also add, and how much needs the identity of its edges?
The probe (FKG-KT, src/r13_controls.py) is trained, with everything but the graph held fixed, on four inputs:
  empty  no graph (the control)
  ER     an Erdos-Renyi graph with as many edges as the graph (seed 2000 + subsample)
  DP     the graph's degree-preserving rewiring (seed 1000 + subsample): same in- and out-degree of every KC
  G      the graph itself
and the ladder ER - empty (any sparse graph), DP - ER (degree sequence), G - DP (edge term: identity of the edges)
and G - empty (total) is reported in first-attempt AUC, paired by training seed, with a t interval over the
(subsample, seed) units. Only the edge term speaks for the relations the graph states.

Input
  --log      CSV with columns user, kc, correct (0/1) and order (any sortable time or position), one row per answer.
             kc may be a name or an integer; rows are sorted by user and order; each learner's first 200 answers are used.
  --graph    optional CSV with columns src, dst (prerequisite -> dependent, in the kc values of --log).
             Without it, the transition-built graph of the manuscript (Eq. 1, support s = 10) is built from the
             training learners of each subsample, as in Section 3.2.
  --name     a short name for the dataset (files are written under <workdir>/data and <workdir>/graphs_r5).
Learners are split 70/10/20 into train/validation/test by a hash of the user id (as in the manuscript), and
--frac of the training learners are kept in each subsample (--subs).

Usage
  python audit/nullgraph_audit.py --log mylog.csv [--graph mygraph.csv] --name mydata --frac 0.1 --subs 0 1 \
         --seeds 3 --workers 2 [--workdir audit_work] [--max_steps 2000]
Output
  <workdir>/runs/<name>/... (one JSON and one prediction file per run), <workdir>/audit_<name>.json and a printed table.
Cost: 4 inputs x seeds x subsamples runs of the probe; on one CPU thread a run takes minutes for logs of
10^4 to 10^5 answers.
"""
import os, sys, json, argparse, subprocess, time
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(os.path.dirname(HERE), 'src')
CONDS = ('empty', 'er_emb', 'dp_emb', 'support_emb')
LADDER = {'ER - empty (any sparse graph)': ('er_emb', 'empty'), 'DP - ER (degree sequence)': ('dp_emb', 'er_emb'),
          'G - DP (edge term)': ('support_emb', 'dp_emb'), 'G - empty (total)': ('support_emb', 'empty')}


def prepare(a):
    """Writes <workdir>/data/<name>.parquet in the manuscript's format, and the graph files when --graph is given."""
    os.makedirs(f'{a.workdir}/data', exist_ok=True); os.makedirs(f'{a.workdir}/graphs_r5', exist_ok=True)
    df = pd.read_csv(a.log)
    miss = {'user', 'kc', 'correct', 'order'} - set(df.columns)
    if miss: sys.exit(f'--log lacks columns {sorted(miss)}')
    df = df.sort_values(['user', 'order'], kind='stable').reset_index(drop=True)
    names = sorted(df.kc.astype(str).unique()); idx = {n: i for i, n in enumerate(names)}
    out = pd.DataFrame(dict(user=df.user.astype(str), kc=df.kc.astype(str).map(idx).astype('int64'), kc_name=df.kc.astype(str),
                            correct=df.correct.astype('int64'), order=np.arange(len(df), dtype='int64')))
    out.to_parquet(f'{a.workdir}/data/{a.name}.parquet', index=False); K = len(names)
    if a.graph:
        sys.path.insert(0, SRC); os.environ['KT_ROOT'] = a.workdir
        from r5_controls import rewire
        g = pd.read_csv(a.graph); A = np.zeros((K, K), np.float32); skipped = 0
        for s, t in zip(g.src.astype(str), g.dst.astype(str)):
            if s in idx and t in idx and s != t: A[idx[s], idx[t]] = 1
            else: skipped += 1
        for sub in a.subs:
            rw, _ = rewire(A, seed=1000 + sub)
            np.savez_compressed(f'{a.workdir}/graphs_r5/{a.name}__f{int(round(a.frac * 100))}__s{sub}.npz',
                                support=A, rewired=rw.astype(np.float32))
        print(f'graph: {int(A.sum())} edges over {K} KCs ({skipped} rows skipped: unknown KC or self-loop)')
    print(f'log: {len(out)} answers, {out.user.nunique()} learners, {K} KCs')


def run(a):
    env = {**os.environ, 'KT_ROOT': a.workdir, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONIOENCODING': 'utf-8'}
    out = f'{a.workdir}/runs/{a.name}'; os.makedirs(out, exist_ok=True)
    jobs = [['--data', a.name, '--frac', str(a.frac), '--sub', str(s), '--cond', c, '--rep', str(r), '--out', out,
             '--max_steps', str(a.max_steps)] for s in a.subs for r in range(a.seeds) for c in CONDS]
    todo, live, t0 = list(jobs), [], time.time()
    while todo or live:
        while todo and len(live) < a.workers:
            live.append(subprocess.Popen([sys.executable, f'{SRC}/r13_controls.py'] + todo.pop(0), env=env))
        time.sleep(3); n = len(live); live = [p for p in live if p.poll() is None]
        if len(live) < n: print(f'{len(jobs) - len(todo) - len(live)}/{len(jobs)} runs done, {(time.time() - t0) / 60:.0f} min', flush=True)
    return out


def analyse(a, out):
    def res(s, c, r):
        tag = f"{a.name}__f{int(round(a.frac * 100))}__s{s}__{c}" + (f'__rep{r}' if r else '') + '__steps'
        return json.load(open(f'{out}/{tag}.json'))
    units = [(s, r) for s in a.subs for r in range(a.seeds)]
    A = {(u, c): res(u[0], c, u[1])['test_auc_first'] for u in units for c in CONDS}
    rep = dict(name=a.name, frac=a.frac, subs=a.subs, seeds=a.seeds, graph='given' if a.graph else 'transition-built',
               edges=res(a.subs[0], 'support_emb', 0)['edges_cond'], auc_first={c: float(np.mean([A[(u, c)] for u in units])) for c in CONDS},
               ladder={})
    print(f"\nfirst-attempt AUC (mean of {len(units)} units): " + ', '.join(f'{c} {v:.4f}' for c, v in rep['auc_first'].items()))
    print(f"{'step':32s} {'mean':>8s}  95% interval        units > 0")
    for k, (x, y) in LADDER.items():
        d = np.array([A[(u, x)] - A[(u, y)] for u in units]); m = float(d.mean())
        h = float(stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float('nan')
        rep['ladder'][k] = dict(mean=m, lo=m - h, hi=m + h, positive=int((d > 0).sum()), n=len(d), per_unit=d.tolist())
        print(f'{k:32s} {m:+.4f}  ({m - h:+.4f}, {m + h:+.4f})  {int((d > 0).sum())}/{len(d)}')
    e = rep['ladder']['G - DP (edge term)']
    rep['reading'] = ('the edge term is distinguishable from zero: the identity of the edges adds to prediction'
                      if e['lo'] > 0 else 'the edge term is not distinguishable from zero: what the graph adds, a graph of the '
                      'same size or degree sequence also adds; a prediction gain alone does not show that its relations are used')
    print('\nreading:', rep['reading'])
    json.dump(rep, open(f'{a.workdir}/audit_{a.name}.json', 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--log', required=True); ap.add_argument('--graph'); ap.add_argument('--name', required=True)
    ap.add_argument('--frac', type=float, default=0.1); ap.add_argument('--subs', type=int, nargs='+', default=[0])
    ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--workdir', default='audit_work'); ap.add_argument('--max_steps', type=int, default=2000)
    a = ap.parse_args(); a.workdir = os.path.abspath(a.workdir)
    prepare(a); analyse(a, run(a))
