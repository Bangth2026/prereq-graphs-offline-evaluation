"""Release 19.0.0 (reviewer report on V8, M3): a replay judge on the logs (Li et al. 2011; Mandel et al. 2014).
A policy's choice at a decision point (learner i, position t) is scored only when it equals the KC the learner actually
practised next (c_{t+1}, necessarily an unattempted KC to be a candidate), with the outcomes observed in the log:
  target rule  y_{t+1}, the observed first-attempt correctness on the matched KC; replay estimate of the policy's distance
               from the target: |mean of y over matched points - tau|, and the mean itself;
  gain rule    the observed change on the matched KC: correctness at the learner's next attempt at the same KC minus y_{t+1}
               (points where the KC is attempted again in the log; secondary).
Policies: every decision model of results_r33/ladder_<corpus>_s0 (three seeds pooled), with no gate and with the passed gate on
the authored graph; the PFA reference; KC-rate, easiest, largest fitted practice gain; random choice (expected value with
weights 1/|candidates|). Intervals: bootstrap over test learners (2,000). Junyi's and DBE-KT22's logging policies were not
randomised, so matches are concentrated where the curriculum and the policy agree; the estimate is biased by the curriculum
and is reported as a third, non-parametric judge with its match rates, not as an unbiased value.
Usage: python r33_replay.py dbe_kt22 ; python r33_replay.py junyi        Output: results_r33/replay_<corpus>.json"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load, rewire
import r13_controls as R13, r14_controls as R14, r32_gkt as G32
from train import seqs
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r33'; TAU = 0.65
corpus = sys.argv[1]; JUNYI = corpus == 'junyi'; frac = 0.25 if JUNYI else 0.5; FT = int(frac * 100)
df = load(corpus, frac, 0); K = int(df.kc.max()) + 1
q, r, _ = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q)); qq = q.numpy(); rn = r.numpy()
if JUNYI:
    Aauth = R14.junyi_map(R14.kc_names(df, K)).astype(np.float32); np.fill_diagonal(Aauth, 0)
    FAM = {'probe': (['empty', 'map_emb', 'map_dp_emb'], 3), 'anchored': (['anc_empty', 'anc_map_emb', 'anc_map_dp_emb'], 10)}
    Pz = np.load(f'{ROOT}/results_r26/papfa_map.npz'); gam = Pz['gam'][:K]
else:
    Aauth = G32.auth_graph('dbe_kt22', df, K)
    FAM = {'probe': (['empty', 'expert_emb', 'expert_dp_emb'], 3), 'sym': (['sym_emb', 'symrw_emb'], 3), 'gkt': (['gkt_empty', 'gkt_auth', 'gkt_authdp'], 3)}
    import r27_cmpc as C27
    gam = C27.parameters('dbe_kt22')[0]['gam'][:K]


def scores(c, rep):
    tag = f'{corpus}__f{FT}__s0__{c}' + (f'__rep{rep}' if rep else '') + '__steps'
    for d in (f'{OUT}/dec_scores', f'{ROOT}/results_r28/dec_scores'):
        if os.path.exists(f'{d}/{tag}.npz'): z = np.load(f'{d}/{tag}.npz'); return z['P'], z['D']
    if c.startswith('gkt_'): z = np.load(f'{ROOT}/results_r32/gkt_scores_dbe_{c}_{rep}.npz'); return z['P'], z['D']
    raise FileNotFoundError(tag)


M = {(c, rep): scores(c, rep) for fam, (cl, ns) in FAM.items() for c in cl for rep in range(ns)}
z = np.load(f'{OUT}/dec_scores/{corpus}__f{FT}__s0__pfa_reference.npz'); M[('reference', 0)] = (z['P'], z['D'])
tr = df[df.split == 'train']; kr = tr.groupby('kc').correct.mean().reindex(range(K)).fillna(tr.correct.mean()).values
Ab = Aauth > 0
pts = []; info = {}
for i in range(n):
    for l, t in enumerate(R13.DUMP_T):
        if t + 1 >= qq.shape[1] or qq[i, t + 1] >= K: continue
        h = qq[i, :t + 1]; seen = np.zeros(K, bool); seen[h[h < K]] = True; idx = np.flatnonzero(~seen)
        if len(idx) < 2 or np.isnan(M[('reference', 0)][0][i, l, 0]): continue
        y = rn[i, :t + 1]; passed = np.zeros(K, bool); hist = {}
        for k_, y_ in zip(h, y):
            if k_ < K: hist.setdefault(k_, []).append(y_)
        for k_, ys in hist.items(): passed[k_] = len(ys) >= 2 and ys[-1] == 1 and ys[-2] == 1
        om = ~((Ab[:, idx] & ~passed[:, None]).any(0)); gated = idx[om] if om.any() else idx
        nxt = int(qq[i, t + 1]); later = np.flatnonzero(qq[i, t + 2:] == nxt)
        gain = float(rn[i, t + 2 + later[0]] - rn[i, t + 1]) if len(later) else np.nan
        pts.append((i, l)); info[(i, l)] = dict(cand=idx, gated=gated, nxt=nxt, y=int(rn[i, t + 1]), gain=gain, new=bool(~seen[nxt]))
learner = np.array([i for i, _ in pts]); ug, gi = np.unique(learner, return_inverse=True); NG = len(ug)


def policy_rows(choose):
    """choose(i, l, cand) -> list of (kc, weight); returns per point (matched weight, weight*y, weight*gain, gain-defined weight)."""
    R = np.zeros((len(pts), 4))
    for j, (i, l) in enumerate(pts):
        I = info[(i, l)]
        for k, w in choose(i, l, I):
            if k == I['nxt']:
                R[j, 0] += w; R[j, 1] += w * I['y']
                if not np.isnan(I['gain']): R[j, 2] += w * I['gain']; R[j, 3] += w
    return R


def model_choice(key, gate, rule):
    Pm, Dm = M[key]
    def f(i, l, I):
        c_ = I['gated'] if gate == 'auth' else I['cand']
        k = c_[np.argmin(np.abs(Pm[i, l, c_] - TAU))] if rule == 'target' else c_[np.argmax(Dm[i, l, c_])]
        return [(int(k), 1.0)]
    return f


POL = {}
for rule in ('target', 'gain'):
    for fam, (cl, ns) in FAM.items():
        for c in cl:
            for gate in ('none', 'auth'):
                POL[(rule, f'{c}|{gate}')] = sum(policy_rows(model_choice((c, rep), gate, rule)) for rep in range(ns)) / ns
    POL[(rule, 'reference|none')] = policy_rows(model_choice(('reference', 0), 'none', rule))
    POL[(rule, 'kc_rate')] = policy_rows(lambda i, l, I: [(int(I['cand'][np.argmin(np.abs(kr[I['cand']] - TAU))]), 1.0)])
    POL[(rule, 'easiest')] = policy_rows(lambda i, l, I: [(int(I['cand'][np.argmax(kr[I['cand']])]), 1.0)])
    POL[(rule, 'largest_gamma')] = policy_rows(lambda i, l, I: [(int(I['cand'][np.argmax(gam[I['cand']])]), 1.0)])
    POL[(rule, 'random')] = policy_rows(lambda i, l, I: [(int(k), 1.0 / len(I['cand'])) for k in I['cand']])


def summ(R, rule, B=2000):
    GS = np.stack([np.bincount(gi, weights=R[:, c], minlength=NG) for c in range(4)], 1)
    def val(S):
        if rule == 'target': return S[1] / S[0] if S[0] > 0 else np.nan
        return S[2] / S[3] if S[3] > 0 else np.nan
    est = val(GS.sum(0)); rb = np.random.default_rng(0); bo = []
    for _ in range(B): bo.append(val(GS[rb.integers(0, NG, NG)].sum(0)))
    bo = np.array(bo); d = np.abs(bo - TAU) if rule == 'target' else bo
    return dict(matched=float(R[:, 0].sum()), match_rate=float(R[:, 0].mean()), estimate=float(est), lo=float(np.nanquantile(bo, .025)), hi=float(np.nanquantile(bo, .975)),
                distance=float(abs(est - TAU)) if rule == 'target' else None, distance_ci=[float(np.nanquantile(d, .025)), float(np.nanquantile(d, .975))] if rule == 'target' else None, _boot=bo)


out = dict(corpus=corpus, points=len(pts), learners=NG, next_kc_is_new=float(np.mean([info[p]['new'] for p in pts])),
           mean_y_next_new=float(np.mean([info[p]['y'] for p in pts if info[p]['new']])), policies={}, contrasts={})
S = {}
for (rule, name), R in POL.items():
    S[(rule, name)] = summ(R, rule); out['policies'][f'{rule}|{name}'] = {k: v for k, v in S[(rule, name)].items() if k != '_boot'}
for rule in ('target', 'gain'):
    for fam, (cl, ns) in FAM.items():
        ctrl = 'empty' if fam == 'sym' else cl[0]
        for a, b in [(c, ctrl) for c in cl if c != ctrl] + [((ctrl, 'auth'), (ctrl, 'none'))]:
            ka = f'{a[0]}|{a[1]}' if isinstance(a, tuple) else f'{a}|none'; kb = f'{b[0]}|{b[1]}' if isinstance(b, tuple) else f'{b}|none'
            if (rule, ka) not in S or (rule, kb) not in S: continue
            ba, bb = S[(rule, ka)]['_boot'], S[(rule, kb)]['_boot']
            if rule == 'target': da, db = np.abs(ba - TAU), np.abs(bb - TAU); est = abs(S[(rule, ka)]['estimate'] - TAU) - abs(S[(rule, kb)]['estimate'] - TAU)
            else: da, db = -ba, -bb; est = -(S[(rule, ka)]['estimate'] - S[(rule, kb)]['estimate'])
            dd = da - db
            out['contrasts'][f'{rule}|{fam}|{ka} - {kb}'] = dict(effect=float(est), lo=float(np.nanquantile(dd, .025)), hi=float(np.nanquantile(dd, .975)))
json.dump(out, open(f'{OUT}/replay_{corpus}.json', 'w'), indent=1)
print(corpus, 'points', len(pts), 'next KC new', round(out['next_kc_is_new'], 3))
for k, v in out['policies'].items(): print(k, 'match', round(v['match_rate'], 3), int(v['matched']), 'est', round(v['estimate'], 3), (round(v['lo'], 3), round(v['hi'], 3)))
for k, v in out['contrasts'].items(): print(k, round(v['effect'], 4), (round(v['lo'], 4), round(v['hi'], 4)))
