"""Release 12.0.0: the closed loop in sim-PFA-mix, a world with graded success probabilities (reviewer report on V8, M5).

In the gated BKT worlds a KC is answered correctly with probability 0.85-0.95 once mastered and 0.15-0.35 before, so no
KC has a true success probability near the target 0.65 and the target rule optimises a bimodal quantity. sim-PFA-mix
(r25_sim.py) has graded skills: P(correct) = g + (1 - s - g) sigmoid(8 (x - 0.5) + theta), so true probabilities
spread over (g, 1 - s) and the target rule can find KCs near 0.65.

Loop: as r25_oracle_gate.py (500 fresh learners, seed 777, perturbed curriculum walk with SD K/3 as in the world's logs,
20 warm-up steps, 40 adaptive steps, common random numbers), with r25_sim.PFALearners. A KC counts as mastered when
x >= 1 (as in the world's logs).
Tracers: the probe at 10% and 25% of the training learners, subsamples 0-2, given the empty graph, G (support of the
subsample), G* (the DBE-KT22 graph) or DP(G*): 24 tracers.
Policies: rule (target, gain) x gate (none; passed gate on G*; passed gate on DP(G*); oracle gate on G*, which opens a
KC when every true prerequisite has x >= 1).
References: random; curriculum walk; regret oracle (KC with true P closest to 0.65); learning oracle (KC with the
largest true expected increase of P after one practice step, computed by stepping a copy of the learner state).
Outcomes per learner: net KCs mastered (x >= 1) after 40 steps; the mean over all KCs of the increase of the true
probability of success (expected score gain, a graded outcome); share of blocked choices; regret against the true model.
Effects: t intervals over the six (subsample, size) cells, as r25_oracle_gate.effect.
Output: results_r26/pfaloop_sim_pfa_mix.json
"""
import os, sys, json, copy, numpy as np, torch
from scipy.stats import t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r20_sim as S, r21_sim as X, r23_gain as G, r25_sim as P
from r20_sim import score_all, TARGET, H, WARM, N_TEST
ROOT = S.ROOT; OUT = f'{ROOT}/results_r26'; os.makedirs(OUT, exist_ok=True)
WORLD = 'sim_pfa_mix'
RUNS = [f'{ROOT}/runs_r25_sim', f'{ROOT}/runs_r26_sim']
CONDS = ('empty', 'support_emb', 'true_emb', 'true_dp_emb')
POLICIES = (('target', 'none'), ('target', 'true'), ('target', 'dp'), ('target', 'oracle'),
            ('gain', 'none'), ('gain', 'true'), ('gain', 'dp'), ('gain', 'oracle'))


def learners(W):
    return P.PFALearners(W, N_TEST, 777, W['K'] / 3)


def run(W, rule, m=None, gate=None, Gg=None):
    L = learners(W); K = W['K']; At = W['A'] > 0
    hq = np.zeros((N_TEST, WARM + H), int); hr = np.zeros((N_TEST, WARM + H), int)
    for t in range(WARM):
        ch = L.walk_choice(); hq[:, t] = ch; hr[:, t] = L.step(ch, walk=True)
    m0 = L.m.sum(1).copy(); p0 = L.p_true().mean(1); blocked = np.zeros(N_TEST); reg = np.zeros(N_TEST)
    for t in range(H):
        T = WARM + t; pt = L.p_true()
        if gate == 'oracle': Ok = X.open_set(At.astype(np.float32), L.m.copy())
        elif gate in ('true', 'dp'): Ok = X.open_set(Gg[gate], X.passed(hq, hr, T, K))
        else: Ok = np.ones((N_TEST, K), bool)
        Ok[~Ok.any(1)] = True
        if rule == 'random':
            rng = np.random.default_rng(1000 + t); ch = rng.integers(0, K, N_TEST)
        elif rule == 'curriculum':
            ch = L.walk_choice()
        elif rule == 'oracle_regret':
            ch = np.where(Ok, np.abs(pt - TARGET), np.inf).argmin(1)
        elif rule == 'oracle_learn':
            gainv = np.zeros((N_TEST, K))
            # expected one-step increase of true P on k after practising k (no answer noise: mean over y)
            x = L.x; l = W['l']; sp = L.speed
            f = np.ones((N_TEST, K))
            for k in range(K):
                pre = L.pre[k]
                if len(pre): f[:, k] = np.minimum(1.0, x[:, pre]).mean(1)
            for y, wy in ((1, pt), (0, 1 - pt)):
                dx = l[None, :] * sp[:, None] * (P.RHO + (1 - P.RHO) * f) * (1 + 0.5 * y)
                z1 = 1 / (1 + np.exp(-(P.SLOPE * (x + dx - 0.5) + L.theta[:, None])))
                p1 = W['g'] + (1 - W['s'] - W['g']) * z1
                gainv += wy * (p1 - pt)
            ch = np.where(Ok, gainv, -np.inf).argmax(1)
        else:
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
        reg += np.abs(pt[np.arange(N_TEST), ch] - TARGET) - np.abs(pt - TARGET).min(1)
        y = L.step(ch, walk=(rule == 'curriculum')); hq[:, T] = ch; hr[:, T] = y
    gain = L.m.sum(1) - m0; score = L.p_true().mean(1) - p0
    return dict(gain=float(gain.mean()), score=float(score.mean()), blocked=float((blocked / H).mean()), regret=float((reg / H).mean()),
                per_learner=dict(gain=gain.tolist(), score=score.tolist()))


def effect(models, key, a, b, what='gain'):
    """a, b: policy keys within each tracer record; or ('input', c1, c0) style handled by caller."""
    cells = {}
    for r in models.values():
        if a in r and b in r:
            cells.setdefault((r['frac'], r['sub']), []).append(np.mean(r[a]['per_learner'][what]) - np.mean(r[b]['per_learner'][what]))
    return _t([np.mean(x) for x in cells.values()])


def effect_input(models, pol, c1, c0, what='gain'):
    cells = {}
    for r in models.values():
        cells.setdefault((r['frac'], r['sub']), {})[r['cond']] = np.mean(r[pol]['per_learner'][what])
    return _t([v[c1] - v[c0] for v in cells.values() if c1 in v and c0 in v])


def _t(v):
    v = np.asarray(v, float); n = len(v); se = v.std(ddof=1) / np.sqrt(n); q = tdist.ppf(0.975, n - 1)
    return dict(mean=float(v.mean()), lo=float(v.mean() - q * se), hi=float(v.mean() + q * se), pos=int((v > 0).sum()), n=n)


def main():
    W = S.load_world(WORLD); Gg = X.gate_graphs(WORLD, W); path = f'{OUT}/pfaloop_{WORLD}.json'
    out = json.load(open(path)) if os.path.exists(path) else dict(world=WORLD, reference={}, models={})
    if not out['reference']:
        for p in ('random', 'curriculum', 'oracle_regret', 'oracle_learn'):
            r = run(W, p); r.pop('per_learner'); out['reference'][p] = r; print('ref', p, r, flush=True)
        # spread of true success probabilities after warm-up (is a KC near 0.65 available?)
        L = learners(W)
        for t in range(WARM): ch = L.walk_choice(); L.step(ch, walk=True)
        pt = L.p_true(); out['p_true_after_warmup'] = dict(share_within_0p05_of_target=float((np.abs(pt - TARGET) <= 0.05).mean()),
                                                            learners_with_one=float((np.abs(pt - TARGET) <= 0.05).any(1).mean()),
                                                            quantiles=np.quantile(pt, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist())
        json.dump(out, open(path, 'w'))
    for frac in (10, 25):
        for sub in (0, 1, 2):
            for cond in CONDS:
                tag = f'{WORLD}__f{frac}__s{sub}__{cond}__steps'
                if tag in out['models']: continue
                f = None
                for d in RUNS:
                    if os.path.exists(f'{d}/{tag}.pt'): f = f'{d}/{tag}.pt'
                if f is None: print('missing', tag); continue
                m = torch.load(f, weights_only=False); js = json.load(open(f[:-3] + '.json'))
                rec = dict(cond=cond, frac=frac / 100, sub=sub, test_auc_first=js['test_auc_first'])
                for rule, gate in POLICIES: rec[f'{rule}|{gate}'] = run(W, rule, m, gate, Gg)
                out['models'][tag] = rec; json.dump(out, open(path, 'w'))
                print(tag, {k: (round(v['gain'], 2), round(v['score'], 3)) for k, v in rec.items() if isinstance(v, dict)}, flush=True)
    E = {}
    for what in ('gain', 'score'):
        for rule in ('target', 'gain'):
            for g in ('true', 'dp', 'oracle'):
                E[f'{what}|{rule}|{g} - none'] = effect(out['models'], None, f'{rule}|{g}', f'{rule}|none', what)
            E[f'{what}|{rule}|true - dp'] = effect(out['models'], None, f'{rule}|true', f'{rule}|dp', what)
            for c1, c0 in (('true_emb', 'empty'), ('true_emb', 'true_dp_emb'), ('support_emb', 'empty')):
                E[f'{what}|{rule}|input {c1} - {c0}'] = effect_input(out['models'], f'{rule}|none', c1, c0, what)
            for g in ('none', 'true', 'oracle'):
                E[f'{what}|{rule}|{g}|mean'] = float(np.mean([r[f'{rule}|{g}'][what] for r in out['models'].values()]))
        E[f'{what}|gain|none - target|none'] = effect(out['models'], None, 'gain|none', 'target|none', what)
    for rule in ('target', 'gain'):
        E[f'regret|{rule}|none|mean'] = float(np.mean([r[f'{rule}|none']['regret'] for r in out['models'].values()]))
        E[f'blocked|{rule}|none|mean'] = float(np.mean([r[f'{rule}|none']['blocked'] for r in out['models'].values()]))
        E[f'blocked|{rule}|true|mean'] = float(np.mean([r[f'{rule}|true']['blocked'] for r in out['models'].values()]))
    out['effects'] = E; json.dump(out, open(path, 'w'), indent=1); print(json.dumps(E, indent=1))


if __name__ == '__main__':
    main()
