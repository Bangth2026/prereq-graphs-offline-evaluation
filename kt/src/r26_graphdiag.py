"""Release 12.0.0: why are true edges detectable in some worlds and not others? (reviewer report on V8, M1(b))

For the true prerequisite graph of each simulated world, and for the Junyi map used by the corpus-matched worlds:
  K, edges, share of KCs with at least one prerequisite, mean in-degree of those KCs, maximum in-degree, depth of the
  DAG (longest path, in edges), transitivity of the undirected graph, mean curriculum distance of an edge (difference
  of curriculum positions divided by K), and the share of edges whose source comes earlier in the curriculum.
Joined with the positive-control results: share of out-of-order first attempts, contrast (proportion correct with all
prerequisites mastered minus with some not), and the edge term at 10% (results_r25/positive_control_r25.json and,
for the corpus-matched worlds, results_r26/cmpc.json). Spearman correlations of the edge term with every property and
with the contrast, over the seven simulated worlds and over the ten worlds (seven plus three corpus-matched).
Output: results_r26/graphdiag.json
"""
import os, sys, json, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); DATA = f'{ROOT}/data'; OUT = f'{ROOT}/results_r26'
WORLDS = ('sim_dbe', 'sim_dbe_mix', 'sim_dbe_mix_soft', 'sim_pfa_mix', 'sim_rnd_mix', 'sim_rndloc_mix', 'sim_a09')


def props(A, order=None):
    A = A > 0; K = A.shape[0]; indeg = A.sum(0); has = indeg > 0
    # longest path in a DAG by topological order (Kahn)
    deg = indeg.copy().astype(int); depth = np.zeros(K, int); stack = list(np.flatnonzero(deg == 0)); seen = 0
    while stack:
        u = stack.pop(); seen += 1
        for v in np.flatnonzero(A[u]):
            depth[v] = max(depth[v], depth[u] + 1); deg[v] -= 1
            if deg[v] == 0: stack.append(v)
    U = (A | A.T).astype(float); tri = np.trace(U @ U @ U) / 6; d = U.sum(1); trip = (d * (d - 1) / 2).sum()
    out = dict(K=int(K), edges=int(A.sum()), share_with_pre=float(has.mean()), mean_indeg_of_those=float(indeg[has].mean()),
               max_indeg=int(indeg.max()), dag_depth=int(depth.max()) if seen == K else None, acyclic=bool(seen == K),
               transitivity=float(3 * tri / trip) if trip else 0.0)
    if order is not None:
        pos = np.empty(K, int); pos[order] = np.arange(K); i, j = np.nonzero(A)
        out.update(mean_curriculum_distance=float(np.mean(np.abs(pos[j] - pos[i])) / K), share_forward=float(np.mean(pos[i] < pos[j])))
    return out


def main():
    pc = json.load(open(f'{ROOT}/results_r25/positive_control_r25.json'))
    res = {}
    for w in WORLDS:
        z = np.load(f'{DATA}/{w}_world.npz') if os.path.exists(f'{DATA}/{w}_world.npz') else np.load(f'{ROOT}/graphs_r20/{w}_world.npz')
        r = props(z['A'], z['order']); r.update({k: pc['worlds'].get(w, {}).get(k) for k in ('share', 'contrast', 'edge', 'ci')}); res[w] = r
    cm = json.load(open(f'{OUT}/cmpc.json')) if os.path.exists(f'{OUT}/cmpc.json') else {}
    P = np.load(f'{OUT}/papfa_map.npz'); mp = props(P['A'])
    for w, v in cm.get('worlds', {}).items():
        r = dict(mp); r.update(share=v['share_unmet'], contrast=v['contrast'], edge=v['edge']['mean'], ci=[v['edge']['lo'], v['edge']['hi']]); res[w] = r
    out = dict(worlds=res, spearman={})
    for label, ws in (('seven', [w for w in WORLDS if res[w]['edge'] is not None]), ('all', [w for w in res if res[w]['edge'] is not None])):
        e = [res[w]['edge'] for w in ws]; S = {}
        for k in ('contrast', 'share', 'share_with_pre', 'mean_indeg_of_those', 'max_indeg', 'dag_depth', 'transitivity', 'mean_curriculum_distance'):
            x = [res[w].get(k) for w in ws]
            if all(v is not None for v in x) and len(set(x)) > 1:
                rho, p = spearmanr(x, e); S[k] = dict(rho=float(rho), p=float(p), n=len(ws))
        out['spearman'][label] = S
    json.dump(out, open(f'{OUT}/graphdiag.json', 'w'), indent=1)
    for w, r in res.items(): print(w, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != 'ci'})
    print(json.dumps(out['spearman'], indent=1))


if __name__ == '__main__':
    main()
