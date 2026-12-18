"""Release 16.0.0 (reviewer report on V5): descriptive additions.
P5.2  Probe decision models on Junyi under the neural judge: per-seed gain-rule shortfall and the share of decision points
      at which the model's choice equals the neural judge's own choice (argmax of its V_J; for the target rule, its P_J
      closest to tau), with the same quantities under PA-PFA (alpha = 1).
m5    Share of the variance of P_J (target rule) over learner-candidate pairs explained by KC fixed effects, per judge.
m7    DBE-KT22: learner-independent gain policies (easiest KC, largest fitted gamma_k) and random choice under PA-PFA.
Output: results_r30/extra.json"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_controls import load
import r13_controls as R13, r28_decision as D8
from r26_papfa_dec import state, judge
from train import seqs
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r30'; TAU = 0.65
D8.CACHE = f'{ROOT}/results_r28/dec_scores'
out = {}
# ---------------- Junyi
P = dict(np.load(f'{ROOT}/results_r26/papfa_map.npz')); P['b0'] = float(P['b0']); Ks = len(P['beta'])
df = load('junyi', 0.25, 0); K = int(df.kc.max()) + 1; q, r, _ = seqs(df, K, 'test'); n = min(R13.DUMP_N, len(q)); qq = q.numpy(); rn = r.numpy()
qn = np.where(qq >= K, Ks, qq)
z = np.load(f'{ROOT}/results_r29/judge_scores.npz'); PJn, DJn = z['P'], z['D']
DIRS = ('runs_r29/dec_anc', 'runs_r28/dec_anc', 'runs_r27/dec', 'runs_r26/dec', 'runs_r24/dec')
M = {}
for c in ('empty', 'support_emb', 'dp_emb', 'map_emb', 'map_dp_emb'):
    for rep in range(3): M[(c, rep)] = D8.model_scores('junyi', 0.25, c, rep, q, r, K, n, DIRS)[:2]
ALL = dict(M)
for c, ns in {'anc_empty': 10, 'anc_support_emb': 3, 'anc_dp_emb': 3, 'anc_map_emb': 10, 'anc_map_dp_emb': 10}.items():
    for rep in range(ns): ALL[(c, rep)] = D8.model_scores('junyi', 0.25, c, rep, q, r, K, n, DIRS)[:2]
zr = np.load(f'{D8.CACHE}/junyi__f25__s0__pfa_reference.npz'); ALL[('reference', 0)] = (zr['P'], zr['D'])
seen = np.zeros((n, len(R13.DUMP_T), K), bool)
for i in range(n):
    for l, t in enumerate(R13.DUMP_T):
        h = qq[i, :t + 1]; seen[i, l, h[h < K]] = True
ok = ~np.isnan(PJn[..., 0])
for v in ALL.values(): ok &= ~np.isnan(v[0][..., 0])
pts = [(i, l) for i, l in zip(*np.nonzero(((~seen).sum(2) >= 2) & ok))]
J = {}
for i, l in pts:
    s, f, last, att = state(qn[i], rn[i], R13.DUMP_T[l], Ks); p1, V1, _ = judge(P, 1.0, s, f, last, att); J[(i, l)] = (p1[:K], V1[:K])
per = {}
for (c, rep), (Pm, Dm) in M.items():
    rec = {}
    for jn in ('neural', 'papfa_1'):
        sg = []; ag = []; st = []; at = []
        for i, l in pts:
            idx = np.flatnonzero(~seen[i, l]); Pj, Vj = (PJn[i, l], DJn[i, l]) if jn == 'neural' else J[(i, l)]
            kg = idx[np.argmax(Dm[i, l, idx])]; kt = idx[np.argmin(np.abs(Pm[i, l, idx] - TAU))]
            sg.append(Vj[idx].max() - Vj[kg]); ag.append(kg == idx[np.argmax(Vj[idx])])
            st.append(abs(Pj[kt] - TAU) - np.abs(Pj[idx] - TAU).min()); at.append(kt == idx[np.argmin(np.abs(Pj[idx] - TAU))])
        rec[jn] = dict(gain_shortfall=float(np.mean(sg)), gain_agree_with_judge=float(np.mean(ag)), target_regret=float(np.mean(st)), target_agree_with_judge=float(np.mean(at)))
    per[f'{c}|{rep}'] = rec
out['probe_seeds_junyi'] = per
from scipy.stats import spearmanr
xs = [v['neural']['gain_agree_with_judge'] for v in per.values()]; ys = [v['neural']['gain_shortfall'] for v in per.values()]
out['probe_seeds_junyi_spearman_agree_shortfall_neural'] = float(spearmanr(xs, ys).statistic)
sh = {}
for jn in ('papfa_0', 'papfa_1', 'papfa_6', 'neural'):
    vv = []; vk = []
    for i, l in pts:
        idx = np.flatnonzero(~seen[i, l])
        if jn == 'neural': pj = PJn[i, l]
        else:
            s, f, last, att = state(qn[i], rn[i], R13.DUMP_T[l], Ks); pj = judge(P, float(jn.split('_')[1]), s, f, last, att)[0][:K]
        vv += pj[idx].tolist(); vk += idx.tolist()
    vv = np.array(vv); vk = np.array(vk); km = np.bincount(vk, weights=vv, minlength=K) / np.maximum(np.bincount(vk, minlength=K), 1)
    sh[jn] = float(1 - ((vv - km[vk]) ** 2).sum() / ((vv - vv.mean()) ** 2).sum())
out['P_share_explained_by_KC_junyi'] = sh
# ---------------- DBE-KT22 anchors for the gain rule
P2, frac, fams, dirs = D8.cfg('dbe_kt22'); Ks2 = len(P2['beta']); df2 = load('dbe_kt22', frac, 0); K2 = int(df2.kc.max()) + 1
q2, r2, _ = seqs(df2, K2, 'test'); n2 = min(R13.DUMP_N, len(q2)); qq2 = q2.numpy(); rn2 = r2.numpy(); qn2 = np.where(qq2 >= K2, Ks2, qq2)
M2 = {}
for c in fams['probe']:
    for rep in range(3): M2[(c, rep)] = D8.model_scores('dbe_kt22', frac, c, rep, q2, r2, K2, n2, dirs)[:2]
seen2 = np.zeros((n2, len(R13.DUMP_T), K2), bool)
for i in range(n2):
    for l, t in enumerate(R13.DUMP_T):
        h = qq2[i, :t + 1]; seen2[i, l, h[h < K2]] = True
ok2 = np.ones(seen2.shape[:2], bool)
for v in M2.values(): ok2 &= ~np.isnan(v[0][..., 0])
pts2 = [(i, l) for i, l in zip(*np.nonzero(((~seen2).sum(2) >= 2) & ok2))]
tr2 = df2[df2.split == 'train']; kr2 = tr2.groupby('kc').correct.mean().reindex(range(K2)).fillna(tr2.correct.mean()).values
dbe = dict(points=len(pts2))
for a in (0.0, 1.0, 6.0):
    rec = {'random': [], 'easiest': [], 'largest_gamma': [], 'probe_control': []}
    for i, l in pts2:
        s, f, last, att = state(qn2[i], rn2[i], R13.DUMP_T[l], Ks2); _, V, _ = judge(P2, a, s, f, last, att); V = V[:K2]
        idx = np.flatnonzero(~seen2[i, l]); best = V[idx].max()
        rec['random'].append(best - V[idx].mean()); rec['easiest'].append(best - V[idx[np.argmax(kr2[idx])]])
        rec['largest_gamma'].append(best - V[idx[np.argmax(P2['gam'][:K2][idx])]])
        rec['probe_control'].append(np.mean([best - V[idx[np.argmax(M2[('empty', rp)][1][i, l, idx])]] for rp in range(3)]))
    dbe[f'alpha_{int(a)}'] = {k: float(np.mean(v)) for k, v in rec.items()}
out['dbe_gain_anchors'] = dbe
json.dump(out, open(f'{OUT}/extra.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'probe_seeds_junyi'}, indent=1))
for k, v in per.items(): print(k, {j: {a: round(b, 3) for a, b in x.items()} for j, x in v.items()})
