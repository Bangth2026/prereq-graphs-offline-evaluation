"""Release 10.0.0: the gain rule on the real corpora (reviewer comment M4, question 4).

Decision models: the probe at 25% of the training learners, subsample 0, the empty-graph control and the support graph
at both entry points; the control with seeds 0 and 100 (rep 0 and 1), the graph with seed 0; retrained with r24_controls.py --save (runs_r24/dec). The retrained
models reproduce the archived decision models: their candidate scores are compared with the archived _cand.npz of
runs_r13 (rep 0) and runs_r14 (rep 1).
Decision points: as Section 6.6 (r13_controls.DUMP_T, the first 400 test learners), candidates all unattempted KCs and
the curriculum window of r22_decisions.py.
Rules: target (predicted success closest to 0.65) and gain (largest predicted one-step increase of the KC's own success,
r23_gain.gain_scores, exact for the probe). For each rule: agreement of the two control seeds, of graph (seed 0) and control (seed
100), i.e. with seeds crossed, and of graph and control sharing initial weights (both seed 0); chance-corrected kappa; overlap of the top-5 sets.
The quality of a gain-rule choice cannot be judged by the three simulators fitted to logs (Rasch, global practice, MIRT):
none of them has KC-specific learning, so under each of them every KC has the same expected gain from practice.
Output: results_r24/gain_real.json
"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import FKGKT3, load
from r14_controls import first_encounter_rank
import r13_controls as R13
import r22_decisions as RD
from r23_gain import gain_scores
from train import seqs
torch.set_num_threads(int(os.environ.get('NT', '1')))
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r24'; os.makedirs(OUT, exist_ok=True)
DEC = f'{ROOT}/runs_r24/dec'
CORPORA = ['assist09', 'assist12', 'assist15', 'assist17', 'junyi', 'algebra05', 'eedi', 'ednet', 'bridge06', 'statics11']
TAU = 0.65


def model(c, cond, rep, K):
    tag = f'{c}__f25__s0__{cond}' + (f'__rep{rep}' if rep else '') + '__steps'
    m = FKGKT3(K, np.zeros((K, K), np.float32), recency=False); m.load_state_dict(torch.load(f'{DEC}/{tag}.pt')); m.eval()
    return m, tag


def scores(m, q, r, K, n):
    """Predicted success P and one-step gain D at every KC, [n, len(T), K] (NaN where the learner's log is shorter)."""
    L = len(R13.DUMP_T); P = np.full((n, L, K), np.nan, np.float32); D = np.full((n, L, K), np.nan, np.float32)
    for li, t in enumerate(R13.DUMP_T):
        if t + 1 >= q.shape[1]: continue
        idx = np.flatnonzero((q[:n, t + 1] < K).numpy())
        for i0 in range(0, len(idx), 16):
            b = idx[i0:i0 + 16]; dl, p = gain_scores(m, q[b, :t + 1].numpy(), r[b, :t + 1].numpy())
            P[b, li] = p[:, :K]; D[b, li] = dl[:, :K]
    return P, D


def main(corpora):
    path = f'{OUT}/gain_real.json'; out = json.load(open(path)) if os.path.exists(path) else {}
    for c in corpora:
        df = load(c, 0.25, 0); K = int(df.kc.max()) + 1; q, r, _ = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q))
        M = {}; check = {}
        for cond, rep in (('empty', 0), ('empty', 1), ('support', 0)):
                m, tag = model(c, cond, rep, K)
                P, D = scores(m, q, r, K, n); M[(cond, rep)] = (P, D)
                arch = f'{ROOT}/runs_r13/{tag}_cand.npz' if rep == 0 else f'{ROOT}/runs_r14/{tag}_cand.npz'
                if os.path.exists(arch):
                    A = np.load(arch)['score'][..., :K].astype(np.float32); ok = ~np.isnan(A) & ~np.isnan(P)
                    check[tag] = float(np.abs(A[ok] - P[ok]).max())
        seen = np.load(f'{ROOT}/runs_r13/{c}__f25__s0__empty__steps_cand.npz')['seen'][:, :, :K]
        rank = first_encounter_rank(df[df.split == 'train'], K)[:K]; rank = np.where(np.isfinite(rank), rank, 10.0)
        cur = RD.current_kc(c, n); win, _ = RD.candidate_sets(seen, cur, rank, None)
        ok = ~np.isnan(M[('support', 0)][0][..., 0])
        res = {'repro_max_abs_diff': check, 'K': K}
        for sname, cset in (('all', ~seen), ('window', win)):
            pts = [(i, l) for i, l in zip(*np.nonzero((cset.sum(2) >= 2) & ok))]
            chance = float(np.mean([1 / cset[i, l].sum() for i, l in pts]))
            def choice(key, rule, i, l):
                P, D = M[key]; idx = np.flatnonzero(cset[i, l])
                return idx[np.argmin(np.abs(P[i, l, idx] - TAU))] if rule == 'target' else idx[np.argmax(D[i, l, idx])]
            def top5(key, rule, i, l):
                P, D = M[key]; idx = np.flatnonzero(cset[i, l]); s = -np.abs(P[i, l, idx] - TAU) if rule == 'target' else D[i, l, idx]
                return set(idx[np.argsort(-s, kind='stable')[:5]])
            R = {'points': len(pts), 'chance': chance, 'mean_candidates': float(np.mean([cset[i, l].sum() for i, l in pts]))}
            for rule in ('target', 'gain'):
                C = {key: np.array([choice(key, rule, i, l) for i, l in pts]) for key in M}
                T5 = {key: [top5(key, rule, i, l) for i, l in pts] for key in M}
                ag = lambda a, b: float(np.mean(C[a] == C[b]))
                jac = lambda a, b: float(np.mean([len(x & y) / len(x | y) for x, y in zip(T5[a], T5[b])]))
                seeds = ag(('empty', 0), ('empty', 1)); crossed = ag(('support', 0), ('empty', 1))
                shared = ag(('support', 0), ('empty', 0)); gseeds = float('nan')
                k = lambda p: (p - chance) / (1 - chance)
                R[rule] = dict(seeds=seeds, crossed=crossed, shared=shared, graph_seeds=gseeds, kappa_seeds=k(seeds), kappa_crossed=k(crossed),
                               kappa_shared=k(shared), top5_jaccard_seeds=jac(('empty', 0), ('empty', 1)),
                               top5_jaccard_crossed=jac(('support', 0), ('empty', 1)))
                if rule == 'gain':
                    Pm = M[('empty', 0)][0]
                    R[rule]['pred_success_of_choice'] = float(np.mean([Pm[i, l, ch] for (i, l), ch in zip(pts, C[('empty', 0)])]))
                    R[rule]['same_as_target'] = float(np.mean(C[('empty', 0)] == np.array([choice(('empty', 0), 'target', i, l) for i, l in pts])))
                    D0 = M[('empty', 0)][1]
                    R[rule]['near_ties_0001'] = float(np.mean([(D0[i, l, np.flatnonzero(cset[i, l])] >= D0[i, l, np.flatnonzero(cset[i, l])].max() - 0.001).sum() for i, l in pts]))
            res[sname] = R
        out[c] = res
        print(c, res['repro_max_abs_diff'], {s: {rl: (round(res[s][rl]['seeds'], 3), round(res[s][rl]['crossed'], 3), round(res[s][rl]['shared'], 3)) for rl in ('target', 'gain')} for s in ('all', 'window')}, flush=True)
        json.dump(out, open(path, 'w'), indent=1)
    done = [c for c in CORPORA if c in out]
    summ = {}
    for s in ('all', 'window'):
        for rl in ('target', 'gain'):
            for key in ('seeds', 'crossed', 'shared', 'kappa_seeds', 'kappa_crossed', 'top5_jaccard_seeds', 'top5_jaccard_crossed'):
                summ[f'{s}|{rl}|{key}'] = float(np.mean([out[c][s][rl][key] for c in done]))
        summ[f'{s}|chance'] = float(np.mean([out[c][s]['chance'] for c in done]))
        summ[f'{s}|gain|same_as_target'] = float(np.mean([out[c][s]['gain']['same_as_target'] for c in done]))
        summ[f'{s}|gain|pred_success_of_choice'] = float(np.mean([out[c][s]['gain']['pred_success_of_choice'] for c in done]))
        summ[f'{s}|gain|near_ties_0001'] = float(np.mean([out[c][s]['gain']['near_ties_0001'] for c in done]))
    out['_summary'] = dict(corpora=done, **summ); json.dump(out, open(path, 'w'), indent=1)
    print(json.dumps(out['_summary'], indent=1))


if __name__ == '__main__':
    main(sys.argv[1:] or CORPORA)
