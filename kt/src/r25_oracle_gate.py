"""Release 11.0.0: an oracle gate in the closed loop (reviewer report on V7, M7 and question 3).

The gate of Section 4.5 opens a KC once each of its prerequisites in the gate graph has been passed (the learner's last
two answers on it correct), a criterion the tutor can observe. The finding that the true gate G* lowers the net mastery
of the gain rule may come from that criterion withholding KCs whose prerequisites are mastered but not yet passed. The
oracle gate opens a KC exactly when every prerequisite of it in G* is truly mastered (the simulated state), so it
separates the value of the graph from the cost of the observable mastery criterion.

Everything else is as r22_simdec.py / r23_gain.py / r23_mixloop.py: worlds sim_dbe, sim_dbe_mix (its own perturbed
learners) and sim_a09, the same 24 tracers per world, 500 learners (seed 777), 20 warm-up steps, 40 adaptive steps;
target and gain rules. If no KC is open, all KCs are candidates (as for the other gates).
Effects (net KCs mastered), mean and t interval over the six (subsample, size) training cells:
  oracle gate - no gate, oracle gate - passed gate G*, for both rules.
Output: results_r25/oracle_gate_<world>.json
"""
import os, sys, json, numpy as np, torch
from scipy.stats import t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r20_sim as S, r21_sim as X, r22_simdec as D, r22_sim as M, r23_gain as G
from r20_sim import score_all, TARGET, H, WARM, N_TEST
ROOT = S.ROOT; OUT = f'{ROOT}/results_r25'; os.makedirs(OUT, exist_ok=True)
SRC = {'sim_dbe': f'{ROOT}/results_r23/decisions_sim_sim_dbe.json', 'sim_a09': f'{ROOT}/results_r23/decisions_sim_sim_a09.json',
       'sim_dbe_mix': f'{ROOT}/results_r23/decisions_sim_sim_dbe_mix.json'}


def learners(world, W):
    if world == 'sim_dbe_mix': return M.MixLearners(W, N_TEST, 777, M.MIX['sim_dbe_mix'][1] * W['K'])
    return S.Learners(W, N_TEST, seed=777)


def run(world, W, rule, m, gate=None):
    L = learners(world, W); K = W['K']; At = W['A'] > 0; Gt = At if gate is None else (gate > 0)
    hq = np.zeros((N_TEST, WARM + H), int); hr = np.zeros((N_TEST, WARM + H), int)
    for t in range(WARM):
        ch = L.walk_choice(); hq[:, t] = ch; hr[:, t] = L.step(ch, walk=True)
    m0 = L.m.sum(1).copy(); blocked = np.zeros(N_TEST); opened = np.zeros(N_TEST); fallback = np.zeros(N_TEST)
    for t in range(H):
        T = WARM + t
        Ok = X.open_set(Gt.astype(np.float32), L.m.copy())                      # every prerequisite in the gate graph truly mastered
        none = ~Ok.any(1); fallback += none; Ok[none] = True; opened += Ok.mean(1)
        if rule == 'target':
            Sc = np.concatenate([score_all(m, hq[i:i + 100, :T], hr[i:i + 100, :T]) for i in range(0, N_TEST, 100)])[:, :K]
        else:
            Sc = np.concatenate([G.gain_scores(m, hq[i:i + 100, :T], hr[i:i + 100, :T])[0] for i in range(0, N_TEST, 100)])[:, :K]
        if Sc.shape[1] < K:
            Sc = np.concatenate([Sc, np.full((N_TEST, K - Sc.shape[1]), np.nan)], 1)
            Ok = Ok & ~np.isnan(Sc); Ok[~Ok.any(1)] = ~np.isnan(Sc[~Ok.any(1)])
        if rule == 'target': ch = np.where(Ok, np.abs(Sc - TARGET), np.inf).argmin(1)
        else: ch = np.where(Ok, np.nan_to_num(Sc, nan=-np.inf), -np.inf).argmax(1)
        blocked += ((At[:, ch].T & ~L.m).any(1)).astype(float)
        y = L.step(ch, walk=False); hq[:, T] = ch; hr[:, T] = y
    gain = L.m.sum(1) - m0
    return dict(gain=float(gain.mean()), blocked=float((blocked / H).mean()), open_share=float((opened / H).mean()),
                fallback_share=float((fallback / H).mean()), per_learner=dict(gain=gain.tolist()))


def effect(models, a, b):
    cells = {}
    for r in models.values():
        if a in r and b in r:
            cells.setdefault((r['frac'], r['sub']), []).append(np.mean(r[a]['per_learner']['gain']) - np.mean(r[b]['per_learner']['gain']))
    v = np.array([np.mean(x) for x in cells.values()]); n = len(v); se = v.std(ddof=1) / np.sqrt(n); q = tdist.ppf(0.975, n - 1)
    return dict(mean=float(v.mean()), lo=float(v.mean() - q * se), hi=float(v.mean() + q * se), pos=int((v > 0).sum()), n=n)


def main(world):
    W = S.load_world(world); src = json.load(open(SRC[world])); out = dict(world=world, models={})
    path = f'{OUT}/oracle_gate_{world}.json'
    for tag, rec in src['models'].items():
        f = None
        for d in D.RUNS:
            if os.path.exists(f'{d}/{tag}.pt'): f = f'{d}/{tag}.pt'
        m = torch.load(f, weights_only=False)
        r = {k: rec[k] for k in ('cond', 'frac', 'sub')}
        for k in ('target|none', 'target|true', 'gain|none', 'gain|true', 'gain|dp', 'target|dp'):
            if k in rec: r[k] = dict(gain=rec[k]['gain'], per_learner=dict(gain=rec[k]['per_learner']['gain']))
        for rule in ('target', 'gain'):
            r[f'{rule}|oracle'] = run(world, W, rule, m)
        out['models'][tag] = r
        print(world, tag, {rl: round(r[f'{rl}|oracle']['gain'], 2) for rl in ('target', 'gain')}, flush=True)
        json.dump(out, open(path, 'w'))
    E = {}
    for rule in ('target', 'gain'):
        for a, b in ((f'{rule}|oracle', f'{rule}|none'), (f'{rule}|oracle', f'{rule}|true'), (f'{rule}|true', f'{rule}|none')):
            E[f'{a} - {b}'] = effect(out['models'], a, b)
        for g in ('none', 'true', 'oracle'):
            E[f'{rule}|{g}|mean'] = float(np.mean([r[f'{rule}|{g}']['gain'] for r in out['models'].values() if f'{rule}|{g}' in r]))
        E[f'{rule}|oracle|blocked'] = float(np.mean([r[f'{rule}|oracle']['blocked'] for r in out['models'].values()]))
        E[f'{rule}|oracle|fallback'] = float(np.mean([r[f'{rule}|oracle']['fallback_share'] for r in out['models'].values()]))
    E['gain|oracle - target|oracle'] = effect(out['models'], 'gain|oracle', 'target|oracle')
    out['effects'] = E; json.dump(out, open(path, 'w'), indent=1)
    print(json.dumps(E, indent=1))


def main_dp(world):
    """Oracle gate on DP(G*) (the rewired gate graph of r21_sim.gate_graphs), so that the oracle gate's edge term
    (oracle G* - oracle DP(G*)) can be read; adds the policies '<rule>|oracle_dp' and the effects to the same file."""
    W = S.load_world(world); G = X.gate_graphs(world, W); path = f'{OUT}/oracle_gate_{world}.json'; out = json.load(open(path))
    for tag, r in out['models'].items():
        f = None
        for d in D.RUNS:
            if os.path.exists(f'{d}/{tag}.pt'): f = f'{d}/{tag}.pt'
        m = torch.load(f, weights_only=False)
        for rule in ('target', 'gain'):
            r[f'{rule}|oracle_dp'] = run(world, W, rule, m, gate=G['dp'])
        print(world, tag, 'dp', {rl: round(r[f'{rl}|oracle_dp']['gain'], 2) for rl in ('target', 'gain')}, flush=True)
    for rule in ('target', 'gain'):
        out['effects'][f'{rule}|oracle - {rule}|oracle_dp'] = effect(out['models'], f'{rule}|oracle', f'{rule}|oracle_dp')
        out['effects'][f'{rule}|oracle_dp|mean'] = float(np.mean([r[f'{rule}|oracle_dp']['gain'] for r in out['models'].values()]))
    json.dump(out, open(path, 'w'), indent=1); print(json.dumps({k: v for k, v in out['effects'].items() if 'dp' in k}, indent=1))


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[2] == 'dp': main_dp(sys.argv[1])
    else: main(sys.argv[1])
