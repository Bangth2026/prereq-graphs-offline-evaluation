"""Release 39.0.0 (contribution: design of offline decision evaluations). How many test learners and how many training
seeds would an offline comparison of two sequencing policies need to detect a given effect, even with a perfect judge?

Input: the per-learner loss sums written by r39_simsub.py with GSDUMP=1 (results_r39/gs_<world>_s0_true_<rule>.npz:
for every decision model, seed and gate, the summed true loss over each test learner's decision points; cnt = points per
learner). For each contrast of the decision ladder (Section 3.5) and each arm, the per-learner mean loss L[x, i]
(seed x, learner i) is split into
    learner component   var over learners of the seed-averaged difference between the arms (paired by learner)
    seed component      sigma_seed^2 = var_x(mean_i L[x, i]) - sigma_int^2 / N, the part of the seed-to-seed variation of
                        an arm's mean loss that does not shrink with more learners (sigma_int^2: learner-by-seed residual)
so that, with N test learners and n seeds per arm,
    Var(effect) = V_learner * N0 / N + sum over arms (sigma_seed^2 + sigma_int^2 / N) / n.
MDE80 = (z_.975 + z_.80) * sqrt(Var): the smallest true effect detected with 80% probability by a two-sided 5% test,
without multiplicity adjustment and with the truth as judge (a floor: offline judges and adjustment only raise it).
Output: results_r39/design.json; printed tables."""
import os, json, numpy as np
from scipy.stats import norm
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r39'
FAMS = {'probe': {'empty': 3, 'true_emb': 3, 'true_dp_emb': 3}, 'anchored': {'anc_empty': 5, 'anc_true_emb': 5, 'anc_true_dp_emb': 5}}
Z = norm.ppf(0.975) + norm.ppf(0.80)
NS = (100, 400, 1600, 6400); SEEDS = (3, 10, 30, 100)


def comps(fam):
    ctrl, gst, gdp = list(FAMS[fam])
    return {'input G* - empty': ((gst, 'none'), (ctrl, 'none')), 'input G* - DP(G*)': ((gst, 'none'), (gdp, 'none')),
            'gate G* - none': ((ctrl, 'gstar'), (ctrl, 'none')), 'gate G* - roots': ((ctrl, 'gstar'), (ctrl, 'roots')),
            'gate G* - random': ((ctrl, 'gstar'), (ctrl, 'rand'))}


def arm(Z_, key, ns):
    return np.stack([Z_[f'{key[0]}|{x}|{key[1]}'] for x in range(ns)]) / Z_['cnt'][None, :]   # seeds x learners


def components(L):
    """sigma_seed^2 and sigma_int^2 of one arm (seeds x learners)."""
    ns, N = L.shape; R = L - L.mean(0, keepdims=True) - L.mean(1, keepdims=True) + L.mean()
    s_int = float((R ** 2).sum() / ((ns - 1) * (N - 1)))
    s_seed = max(0.0, float(np.var(L.mean(1), ddof=1)) - s_int / N)
    return s_seed, s_int


res = {}
for world in ('sim_pfa_mix', 'sim_dbe_mix', 'sim_junyi_mix'):
    for rule in ('gain', 'target'):
        p = f'{OUT}/gs_{world}_s0_true_{rule}.npz'
        if not os.path.exists(p): continue
        Z_ = np.load(p); N0 = len(Z_['cnt'])
        for fam, conds in FAMS.items():
            ctrl = list(conds)[0]
            base = float(arm(Z_, (ctrl, 'none'), conds[ctrl]).mean())
            # the manuscript's seed SD (pooled over the family's inputs, no gate): the unit of the decision effects
            ss = sum(np.var(arm(Z_, (c, 'none'), ns).mean(1), ddof=1) * (ns - 1) for c, ns in conds.items())
            sd_unit = float(np.sqrt(ss / sum(ns - 1 for ns in conds.values())))
            for name, (a, b) in comps(fam).items():
                La, Lb = arm(Z_, a, conds[a[0]]), arm(Z_, b, conds[b[0]])
                eff = float(La.mean() - Lb.mean())
                if a[0] == b[0]:   # two gates on the same trained models: paired by seed and by learner
                    D = La - Lb; ns_ = D.shape[0]; sD, iD = components(D)
                    sL = max(0.0, float(np.var(D.mean(0), ddof=1)) - iD / ns_)
                    def var(N, n): return sL / N + (sD + iD / N) / n
                    sa, sb, ia, ib = sD, 0.0, iD, 0.0
                else:              # two inputs: different trained models, paired by learner only
                    (sa, ia), (sb, ib) = components(La), components(Lb); d = La.mean(0) - Lb.mean(0)
                    sL = max(0.0, float(np.var(d, ddof=1)) - ia / La.shape[0] - ib / Lb.shape[0])
                    def var(N, n): return sL / N + (sa + ia / N) / n + (sb + ib / N) / n
                v_learn = sL
                mde = {f'{N}|{n}': float(Z * np.sqrt(var(N, n))) for N in NS + (N0,) for n in SEEDS + (conds[a[0]],)}
                # seeds per arm needed to detect the true effect at the current number of learners (inf if never)
                need = None
                for n in range(2, 100001):
                    if Z * np.sqrt(var(N0, n)) <= abs(eff): need = n; break
                floor_learners = float(Z * np.sqrt((sa + sb) / conds[a[0]]))   # MDE with infinitely many learners, current seeds
                res[f'{world}|{rule}|{fam}|{name}'] = dict(effect=eff, relative=eff / base, in_seed_sd=eff / sd_unit, sd_unit=sd_unit,
                    control_loss=base, N0=N0, seeds_now=conds[a[0]], v_learner=v_learn, seed_var=[sa, sb], int_var=[ia, ib],
                    share_seed=float(((sa + sb) / conds[a[0]]) / var(N0, conds[a[0]])) if var(N0, conds[a[0]]) > 0 else None,   # share no number of learners removes
                    mde=mde, mde_now_sd=float(Z * np.sqrt(var(N0, conds[a[0]])) / sd_unit),
                    mde_inf_learners_sd=floor_learners / sd_unit, seeds_needed=need)
json.dump(res, open(f'{OUT}/design.json', 'w'), indent=1)
print(f"{'world|rule|family|contrast':58s} {'true eff (SD)':>13s} {'MDE now':>8s} {'MDE N=inf':>9s} {'fixed share':>10s} {'seeds needed':>12s}")
for k, v in res.items():
    print(f"{k:58s} {v['in_seed_sd']:+13.2f} {v['mde_now_sd']:8.2f} {v['mde_inf_learners_sd']:9.2f} {(v['share_seed'] if v['share_seed'] is not None else float('nan')):10.2f} {str(v['seeds_needed']):>12s}")
