"""Release 19.0.0 (reviewer report on UMUAI 30.11 V8, M2, M5, M6.4): the decision ladder with judges made symmetric.

Judges (each scores every decision model's choices at the same decision points):
  papfa_a       PA-PFA as in earlier releases, fitted on ALL training learners (including the decision models' subsample), alpha = a
  papfaout_a    PA-PFA refitted on the training learners OUTSIDE the decision models' subsample (M2, second point), alpha = a
  nn_empty      the empty-graph probe trained outside the subsample (releases 15 and 18)
  nn_auth       the same probe trained outside the subsample WITH the authored graph (Junyi map; DBE-KT22 oriented relations)
  nn_authdp     ... with its degree-preserving rewiring (M2, first point)
  nn_sym        (DBE-KT22) ... with the relations as a symmetric adjacency
Decision models (families; three seeds unless stated): probe (empty, authored, rewired), anchored (Junyi; empty, map,
rewired map), sym (DBE-KT22: relations as symmetric adjacency and its rewiring, M5), GKT (DBE-KT22, release 18).
Gates on the control: passed gate on the authored graph (auth), on its rewiring (dp), roots only, random of the same size.
Effects: input auth - empty, input auth - rewired, gate auth - none, gate auth - roots, gate auth - dp; for DBE-KT22 also
input sym - empty, input sym - symrw. Intervals as in releases 15 to 18 (two-level bootstrap over learners and seeds; in seed
SDs with a chi-square draw of the seed SD).
Usage: python r33_ladder.py junyi 0 ; python r33_ladder.py junyi 1 ; python r33_ladder.py dbe_kt22 0 ; python r33_ladder.py dbe_kt22 1
Output: results_r33/ladder_<corpus>_s<sub>.json"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import chi2
from r5_controls import load, rewire, FKGKT3
import r13_controls as R13, r14_controls as R14, r28_decision as D8, r32_gkt as G32, r33_controls as C33
import r26_papfa as PA
from r26_papfa_dec import state, judge
from r27_controls import fit_reference, Anchored
from train import seqs
torch.set_num_threads(int(os.environ.get('NT', '1')))
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r33'; CACHE = f'{OUT}/dec_scores'; os.makedirs(CACHE, exist_ok=True)
TAU = 0.65
corpus = sys.argv[1]; sub = int(sys.argv[2])
JUNYI = corpus == 'junyi'; frac = 0.25 if JUNYI else 0.5; FT = int(frac * 100)
df = load(corpus, frac, sub); K = int(df.kc.max()) + 1; full = load(corpus, 1.0, 0)

# ------------------------------------------------------------------ PA-PFA (all training learners, and outside the subsample)
if JUNYI:
    Pz = np.load(f'{ROOT}/results_r26/papfa_map.npz'); Pall = {k: Pz[k] for k in Pz.files}; Aj = Pall['A'] > 0
else:
    import r27_cmpc as C27
    Pall, _, _ = C27.parameters('dbe_kt22'); Aj = Pall['A'] > 0
Pall['b0'] = float(Pall['b0']); Ks = len(Pall['beta'])
cp = f'{OUT}/papfa_out_{corpus}_s{sub}.npz'
if os.path.exists(cp): z = np.load(cp); Pout = {k: z[k] for k in z.files}; Pout['b0'] = float(Pout['b0'])
else:
    keep = set(df.loc[df.split == 'train', 'user']); fo = full[(full.split != 'train') | ~full.user.isin(keep)].reset_index(drop=True)
    tq, tr_, _ = seqs(fo, Ks, 'train'); m = PA.PAPFA(tq.numpy(), tr_.numpy(), Ks, Pall['A'].astype(np.float32))
    Pout = dict(beta=m.beta, gam=m.gam, rho=m.rho, w=m.w, b0=m.b0, eta=m.eta, A=Pall['A'], n_rows=m.n_rows, n_learners=len(set(fo.loc[fo.split == 'train', 'user'])))
    np.savez_compressed(cp, **Pout); Pout['b0'] = float(Pout['b0'])
print('PA-PFA eta all', np.round(Pall['eta'], 3), 'outside', np.round(Pout['eta'], 3), flush=True)

# ------------------------------------------------------------------ decision models
q, r, _ = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q)); qq = q.numpy(); rn = r.numpy(); qn = np.where(qq >= K, Ks, qq)
if JUNYI:
    Aauth = R14.junyi_map(R14.kc_names(df, K)).astype(np.float32); np.fill_diagonal(Aauth, 0)
    if sub == 0:
        FAM = {'probe': (['empty', 'map_emb', 'map_dp_emb'], 3), 'anchored': (['anc_empty', 'anc_map_emb', 'anc_map_dp_emb'], 10)}
        DIRS = ('runs_r29/dec_anc', 'runs_r28/dec_anc', 'runs_r27/dec', 'runs_r26/dec', 'runs_r24/dec')
    else:
        FAM = {'probe': (['empty', 'map_emb', 'map_dp_emb'], 3), 'anchored': (['anc_empty', 'anc_map_emb', 'anc_map_dp_emb'], 3)}
        DIRS = ('runs_r33/dec_s1',)
else:
    Aauth = G32.auth_graph('dbe_kt22', df, K)
    FAM = {'probe': (['empty', 'expert_emb', 'expert_dp_emb'], 3), 'sym': (['empty', 'sym_emb', 'symrw_emb'], 3), 'gkt': (['gkt_empty', 'gkt_auth', 'gkt_authdp'], 3)}
    DIRS = ('runs_r28/dec_dbe', 'runs_r33/dec_dbe')
Adp = rewire(Aauth, seed=1000 + sub)[0].astype(np.float32)


def path_of(c, rep):
    tag = f'{corpus}__f{FT}__s{sub}__{c}' + (f'__rep{rep}' if rep else '') + '__steps'
    for d in DIRS + ('runs_r32/gkt',):
        if os.path.exists(f'{ROOT}/{d}/{tag}.pt'): return f'{ROOT}/{d}/{tag}', tag
    raise FileNotFoundError(tag)


def model_scores(c, rep):
    base, tag = path_of(c, rep)
    for cdir in (CACHE, f'{ROOT}/results_r28/dec_scores'):
        if os.path.exists(f'{cdir}/{tag}.npz'): z = np.load(f'{cdir}/{tag}.npz'); return z['P'], z['D'], base
    if c.startswith('gkt_'):
        A = np.zeros((K, K), np.float32) if c == 'gkt_empty' else (Aauth if c == 'gkt_auth' else rewire(Aauth, seed=1000 + sub)[0].astype(np.float32))
        gp = f'{ROOT}/results_r32/gkt_scores_dbe_{c}_{rep}.npz'
        if sub == 0 and os.path.exists(gp): z = np.load(gp); P_, D_ = z['P'], z['D']  # release-18 cache holds subsample 0 only
        else: P_, D_ = G32.gkt_scores(G32.load_gkt(base, A), q, r, K, n)
    else:
        m0 = FKGKT3(K, np.zeros((K, K), np.float32), recency=False)
        if c.startswith('anc_'):
            z = {k: np.zeros(K) for k in ('beta', 'gam', 'rho')}; z['w'] = np.zeros(3); z['b0'] = 0.0
            m = Anchored(m0, z, K); m.load_state_dict(torch.load(f'{base}.pt')); m.eval(); P_, D_ = D8.scores(m, q, r, K, n, True)
        else:
            m0.load_state_dict(torch.load(f'{base}.pt')); m0.eval(); P_, D_ = D8.scores(m0, q, r, K, n, False)
    np.savez_compressed(f'{CACHE}/{tag}.npz', P=P_, D=D_); return P_, D_, base


M = {}; AUC = {}
for fam, (cl, ns) in FAM.items():
    for c in cl:
        for rep in range(ns):
            if (c, rep) in M: continue
            P_, D_, base = model_scores(c, rep); M[(c, rep)] = (P_, D_); AUC[f'{c}|{rep}'] = D8.first_auc(base)
cpr = f'{CACHE}/{corpus}__f{FT}__s{sub}__pfa_reference.npz'
if os.path.exists(cpr): z = np.load(cpr); M[('reference', 0)] = (z['P'], z['D'])
else: M[('reference', 0)] = D8.scores(fit_reference(df, K), q, r, K, n, 'ref'); np.savez_compressed(cpr, P=M[('reference', 0)][0], D=M[('reference', 0)][1])
print('models scored', len(M), flush=True)

# ------------------------------------------------------------------ neural judges
NN = {}
jf = '75' if JUNYI else '51'
cands = {'nn_empty': [f'runs_r29/judge/{corpus}__f75__s{sub}__empty__steps', f'runs_r32/judge/{corpus}__f51__s{sub}__empty__steps', f'runs_r33/judge/{corpus}__f{jf}__s{sub}__empty__steps'],
         'nn_auth': [f'runs_r33/judge/{corpus}__f{jf}__s{sub}__{"map_emb" if JUNYI else "expert_emb"}__steps'],
         'nn_authdp': [f'runs_r33/judge/{corpus}__f{jf}__s{sub}__{"map_dp_emb" if JUNYI else "expert_dp_emb"}__steps'],
         'nn_sym': [] if JUNYI else [f'runs_r33/judge/{corpus}__f{jf}__s{sub}__sym_emb__steps']}
for jn, paths in cands.items():
    for p in paths:
        if not os.path.exists(f'{ROOT}/{p}.pt'): continue
        cj = f'{CACHE}/judge_{os.path.basename(p)}_on_s{sub}.npz'
        if os.path.exists(cj): z = np.load(cj); NN[jn] = (z['P'], z['D']); break
        sd_ = torch.load(f'{ROOT}/{p}.pt'); Kj = sd_['base.E.weight'].shape[0] - 1
        mj = FKGKT3(Kj, np.zeros((Kj, Kj), np.float32), recency=False); mj.load_state_dict(sd_); mj.eval()
        Pj, Dj = D8.scores(mj, torch.where(q >= K, torch.full_like(q, Kj), q), r, Kj, n, False); Pj, Dj = Pj[..., :K], Dj[..., :K]
        np.savez_compressed(cj, P=Pj, D=Dj); NN[jn] = (Pj, Dj); break
    print('judge', jn, 'found' if jn in NN else 'missing', flush=True)

# ------------------------------------------------------------------ decision points, gates
seen = np.zeros((n, len(R13.DUMP_T), K), bool)
for i in range(n):
    for l, t in enumerate(R13.DUMP_T):
        h = qq[i, :t + 1]; seen[i, l, h[h < K]] = True
ok = np.ones(seen.shape[:2], bool)
for v in list(M.values()) + list(NN.values()): ok &= ~np.isnan(v[0][..., 0])
pts = [(i, l) for i, l in zip(*np.nonzero(((~seen).sum(2) >= 2) & ok))]; grp = np.array([i for i, _ in pts])
ug, gi = np.unique(grp, return_inverse=True); NG = len(ug); cnt = np.bincount(gi, minlength=NG)
Ab = Aauth[:K, :K] > 0; Adb = Adp[:K, :K] > 0; roots = ~Ab.any(0)
tr = df[df.split == 'train']; kr = tr.groupby('kc').correct.mean().reindex(range(K)).fillna(tr.correct.mean()).values
rng = np.random.default_rng(7); G = {}; JV = {}
JUD = {f'papfa_{a}': (Pall, float(a)) for a in (0, 1, 6)}; JUD.update({f'papfaout_{a}': (Pout, float(a)) for a in (0, 1, 6)})
for i, l in pts:
    t = R13.DUMP_T[l]; s, f, last, att = state(qn[i], rn[i], t, Ks)
    for jn, (PP, a) in JUD.items(): p_, V_, ps = judge(PP, a, s, f, last, att); JV[(jn, i, l)] = (p_[:K], V_[:K])
    for jn, (Pj, Dj) in NN.items(): JV[(jn, i, l)] = (Pj[i, l], Dj[i, l])
    h = qq[i, :t + 1]; y = rn[i, :t + 1]; passed = np.zeros(K, bool); hist = {}
    for k_, y_ in zip(h, y):
        if k_ < K: hist.setdefault(k_, []).append(y_)
    for k_, ys in hist.items(): passed[k_] = len(ys) >= 2 and ys[-1] == 1 and ys[-2] == 1
    idx = np.flatnonzero(~seen[i, l]); om = ~((Ab[:, idx] & ~passed[:, None]).any(0)); od = ~((Adb[:, idx] & ~passed[:, None]).any(0))
    m_ = int(om.sum()) if om.any() else len(idx)
    G[(i, l)] = dict(none=[idx], auth=[idx[om] if om.any() else idx], dp=[idx[od] if od.any() else idx], roots=[idx[roots[idx]] if roots[idx].any() else idx],
                     rand=[rng.choice(idx, m_, replace=False) for _ in range(5)])
GATES = ('none', 'auth', 'dp', 'roots', 'rand')
out = dict(corpus=corpus, sub=sub, points=len(pts), learners=NG, auc_first=AUC, eta_all=Pall['eta'].tolist(), eta_out=Pout['eta'].tolist(),
           papfa_out_rows=int(Pout.get('n_rows', 0)), judges={}, kc_share={})
for jn in list(JUD) + list(NN):
    for comp, nm in ((1, 'V'), (0, 'P')):
        vv = np.concatenate([JV[(jn, i, l)][comp][G[(i, l)]['none'][0]] for i, l in pts]); vk = np.concatenate([G[(i, l)]['none'][0] for i, l in pts])
        km = np.bincount(vk, weights=vv, minlength=K) / np.maximum(np.bincount(vk, minlength=K), 1)
        out['kc_share'][f'{jn}|{nm}'] = float(1 - ((vv - km[vk]) ** 2).sum() / ((vv - vv.mean()) ** 2).sum())
    R = {}
    for rule in ('gain', 'target'):
        def loss(i, l, k):
            Pj, Vj = JV[(jn, i, l)]; idx = G[(i, l)]['none'][0]
            return abs(Pj[k] - TAU) - np.abs(Pj[idx] - TAU).min() if rule == 'target' else Vj[idx].max() - Vj[k]
        pick = lambda Pm, Dm, i, l, c_: c_[np.argmin(np.abs(Pm[i, l, c_] - TAU))] if rule == 'target' else c_[np.argmax(Dm[i, l, c_])]
        Q = {}
        for key, (Pm, Dm) in M.items():
            for g in GATES: Q[(key, g)] = np.array([np.mean([loss(i, l, pick(Pm, Dm, i, l, c_)) for c_ in G[(i, l)][g]]) for i, l in pts])
        none0 = lambda i, l: G[(i, l)]['none'][0]
        anchors = dict(random=float(np.mean([np.mean([loss(i, l, k) for k in none0(i, l)]) for i, l in pts])),
                       kc_rate_rule=float(np.mean([loss(i, l, none0(i, l)[np.argmin(np.abs(kr[none0(i, l)] - TAU))]) for i, l in pts])),
                       largest_gamma=float(np.mean([loss(i, l, none0(i, l)[np.argmax(Pall['gam'][:K][none0(i, l)])]) for i, l in pts])),
                       reference=float(Q[(('reference', 0), 'none')].mean()))
        GS = {k_: np.bincount(gi, weights=v, minlength=NG) for k_, v in Q.items()}
        res = dict(anchors=anchors, families={})
        for fam, (cl, ns) in FAM.items():
            ctrl, au, dp = cl; means = {f'{c}|{g}|{x}': float(Q[((c, x), g)].mean()) for c in cl for x in range(ns) for g in GATES}
            dfree = len(cl) * (ns - 1); sd = float(np.sqrt(sum(np.var([means[f'{c}|none|{x}'] for x in range(ns)], ddof=1) * (ns - 1) for c in cl) / dfree))
            base_loss = float(np.mean([means[f'{ctrl}|none|{x}'] for x in range(ns)]))
            comps = {'input auth - empty': ((au, 'none'), (ctrl, 'none')), 'input auth - rewired': ((au, 'none'), (dp, 'none')),
                     'gate auth - none (control)': ((ctrl, 'auth'), (ctrl, 'none')), 'gate auth - roots (control)': ((ctrl, 'auth'), (ctrl, 'roots')),
                     'gate auth - dp (control)': ((ctrl, 'auth'), (ctrl, 'dp')), 'gate auth - random (control)': ((ctrl, 'auth'), (ctrl, 'rand'))}
            rb = np.random.default_rng(0); E = {}
            for k_, (a_, b_) in comps.items():
                bo = []; bs = []
                for _ in range(2000):
                    ii = rb.integers(0, NG, NG); cc = cnt[ii].sum(); s_ = sd * np.sqrt(dfree / rb.chisquare(dfree))
                    e = (np.mean([GS[((a_[0], x), a_[1])][ii].sum() / cc for x in rb.integers(0, ns, ns)])
                         - np.mean([GS[((b_[0], x), b_[1])][ii].sum() / cc for x in rb.integers(0, ns, ns)]))
                    bo.append(e); bs.append(e / s_)
                m_ = np.mean([means[f'{a_[0]}|{a_[1]}|{x}'] for x in range(ns)]) - np.mean([means[f'{b_[0]}|{b_[1]}|{x}'] for x in range(ns)])
                E[k_] = dict(mean=float(m_), lo=float(np.quantile(bo, .025)), hi=float(np.quantile(bo, .975)), relative=float(m_ / base_loss),
                             in_seed_sd=float(m_ / sd), sd_lo=float(np.quantile(bs, .025)), sd_hi=float(np.quantile(bs, .975)))
            res['families'][fam] = dict(means=means, seed_sd=sd, seed_df=dfree, seed_sd_ci=[float(sd * np.sqrt(dfree / chi2.ppf(.975, dfree))), float(sd * np.sqrt(dfree / chi2.ppf(.025, dfree)))],
                                        control_loss=base_loss, effects=E)
        R[rule] = res
    out['judges'][jn] = R
    json.dump(out, open(f'{OUT}/ladder_{corpus}_s{sub}.json', 'w'), indent=1)
    for rule in ('gain', 'target'):
        print(jn, rule, {k: round(v, 4) for k, v in R[rule]['anchors'].items()}, flush=True)
        for fam, F in R[rule]['families'].items():
            print('  ', fam, 'ctrl', round(F['control_loss'], 4), 'sd', round(F['seed_sd'], 4),
                  {k.replace(' (control)', ''): (round(e['in_seed_sd'], 1), round(e['sd_lo'], 1), round(e['sd_hi'], 1)) for k, e in F['effects'].items()}, flush=True)
print(out['kc_share'])
