"""Release 11.0.0: the KC-rate rule under the causal PFA simulator (r25_pfa_sim.py), same decision points and candidate
sets: the target rule applied to each candidate's proportion correct among the training learners at 25% (subsample 0,
prior 0.5 of weight 5). Adds 'kcrate' to results_r25/pfa_sim.json (regret per corpus and set, and the mean over corpora
against the control's regret)."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r25_pfa_sim as P
from r5_controls import load
from r14_controls import first_encounter_rank
import r13_controls as R13, r22_decisions as RD
from train import seqs
TAU = 0.65


def corpus(c):
    df = load(c, 0.25, 0); K = int(df.kc.max()) + 1; tr = df[df.split == 'train']
    n_c = tr.groupby('kc').correct.agg(['sum', 'count']).reindex(range(K)).fillna(0)
    rate = ((n_c['sum'] + 2.5) / (n_c['count'] + 5)).values
    full = load(c, 1.0, 0); Ks = max(K, int(full.kc.max()) + 1)
    tq, tr_, _ = seqs(full, Ks, 'train'); sim = P.PFA(tq.numpy(), tr_.numpy(), Ks)
    q, r, _ = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q)); qn, rn = q.numpy(), r.numpy(); qn = np.where(qn >= K, Ks, qn)
    seen = np.load(f'{P.ROOT}/runs_r13/{c}__f25__s0__empty__steps_cand.npz')['seen'][:, :, :K]
    rank = first_encounter_rank(tr, K)[:K]; rank = np.where(np.isfinite(rank), rank, 10.0)
    cur = RD.current_kc(c, n); win, _ = RD.candidate_sets(seen, cur, rank, None)
    ok = np.array([[R13.DUMP_T[l] + 1 < q.shape[1] and q[i, R13.DUMP_T[l] + 1] < K for l in range(len(R13.DUMP_T))] for i in range(n)])
    out = {}
    for sname, cset in (('all', ~seen[:n]), ('window', win[:n])):
        reg = []
        for i, l in zip(*np.nonzero((cset.sum(2) >= 2) & ok)):
            idx = np.flatnonzero(cset[i, l]); Ps = sim.p_and_gain(qn[i], rn[i], R13.DUMP_T[l])[0][:K]
            k = idx[np.argmin(np.abs(rate[idx] - TAU))]; reg.append(np.abs(Ps[k] - TAU) - np.abs(Ps[idx] - TAU).min())
        out[sname] = float(np.mean(reg))
    return out


if __name__ == '__main__':
    path = f'{P.OUT}/pfa_sim.json'; D = json.load(open(path)); res = {}
    for c in P.CORPORA:
        res[c] = corpus(c); print(c, res[c], 'control', {s: round(D[c][s]['target']['regret']['ctrl0'], 4) for s in ('all', 'window')}, flush=True)
    summ = {}
    for s in ('all', 'window'):
        kr = np.array([res[c][s] for c in P.CORPORA]); tr = np.array([(D[c][s]['target']['regret']['ctrl0'] + D[c][s]['target']['regret']['ctrl1'] + D[c][s]['target']['regret']['graph0']) / 3 for c in P.CORPORA])
        summ[s] = dict(kcrate=float(kr.mean()), tracers=float(tr.mean()), kcrate_lower=int((kr < tr).sum()), diff=P.tint(kr - tr))
    D['kcrate'] = dict(per_corpus=res, summary=summ); json.dump(D, open(path, 'w'), indent=1); print(json.dumps(summ, indent=1))
