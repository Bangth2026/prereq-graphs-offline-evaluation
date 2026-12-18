"""Release 17.0.0 (reviewer report on V6), descriptive additions.
m4   Rank agreement with the truth in the positive controls restricted to the configurations a platform would compare
     (probe, anchored and reference decision models with no gate, a gate on G*, on DP(G*), or the roots gate); and
     the mechanism of PA-PFA alpha = 1 in sim_dbe_mix: its fitted prerequisite weights, the share of its value V_J due to
     successor terms, and the correlation of that share with the KC's number of successors.
m12  How often the passed gate on the map opens no candidate (fallback to all), on Junyi and DBE-KT22.
Output: results_r31/extra.json"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr
from r5_controls import load
import r13_controls as R13, r20_controls as R20, r26_papfa as PA, r28_decision as D8
from r26_papfa_dec import state, judge
from train import seqs
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r31'; os.makedirs(OUT, exist_ok=True)
out = {}
PLAT = ('none', 'gstar', 'dp', 'roots')
for name, path in (('sim_dbe_mix', f'{ROOT}/results_r30/simdec.json'), ('sim_pfa_mix', f'{OUT}/simdec_pfa.json')):
    if not os.path.exists(path): continue
    o = json.load(open(path)); rec = {}
    for jn in ('papfa_0', 'papfa_1', 'neural'):
        for tn in ('true', 'true_succ'):
            for rule in ('gain', 'target'):
                if tn == 'true_succ' and rule == 'target': continue
                a = o['judges'][jn][rule]['policy_means']; b = o['judges'][tn][rule]['policy_means']; ks = sorted(k for k in a if k.split('|')[2] in PLAT)
                rho = spearmanr([a[k] for k in ks], [b[k] for k in ks]); rec[f'{jn}|{tn}|{rule}'] = dict(spearman=float(rho.statistic), n=len(ks))
    out[f'rank_agreement_platform_{name}'] = rec
# mechanism of PA-PFA alpha = 1 in sim_dbe_mix


class _A:
    cond = 'true_emb'; data = 'sim_dbe_mix'


full = load('sim_dbe_mix', 1.0, 0); K = int(full.kc.max()) + 1; Gs = R20.authored(_A(), full, K).astype(np.float32)
tq, tr_, _ = seqs(full, K, 'train'); pa = PA.PAPFA(tq.numpy(), tr_.numpy(), K, Gs)
P = dict(beta=np.asarray(pa.beta), gam=np.asarray(pa.gam), rho=np.asarray(pa.rho), w=np.asarray(pa.w), b0=float(pa.b0), eta=np.asarray(pa.eta), A=Gs)
df = load('sim_dbe_mix', 0.25, 0); q, r, _ = seqs(df, K, 'test'); qq = q.numpy(); rn = r.numpy(); outdeg = (Gs > 0).sum(1)
sh = []; cor = []; pick1 = []; pick0 = []
for i in range(200):
    for l, t in enumerate(R13.DUMP_T):
        st = state(np.where(qq[i] >= K, K, qq[i]), rn[i], t, K); _, V0, _ = judge(P, 0.0, *st); _, V1, _ = judge(P, 1.0, *st)
        seen = np.zeros(K, bool); h = qq[i, :t + 1]; seen[h[h < K]] = True; idx = np.flatnonzero(~seen)
        if len(idx) < 2: continue
        d = V1[idx] - V0[idx]; sh.append(float(np.abs(d).sum() / max(np.abs(V1[idx]).sum(), 1e-12)))
        pick1.append(outdeg[idx[np.argmax(V1[idx])]]); pick0.append(outdeg[idx[np.argmax(V0[idx])]])
        if np.std(d) > 0: cor.append(float(np.corrcoef(d, outdeg[idx])[0, 1]))
out['papfa1_mechanism_sim_dbe_mix'] = dict(eta=[float(x) for x in P['eta']], successor_share_of_V=float(np.mean(sh)), corr_successor_part_outdegree=float(np.mean(cor)),
                                         mean_outdegree_of_choice_alpha1=float(np.mean(pick1)), mean_outdegree_of_choice_alpha0=float(np.mean(pick0)), mean_outdegree=float(outdeg.mean()))
# gate fallback on Junyi and DBE-KT22
for corpus in ('junyi', 'dbe_kt22'):
    Pj, frac, fams, dirs = D8.cfg(corpus); Ks = len(Pj['beta']); d2 = load(corpus, frac, 0); K2 = int(d2.kc.max()) + 1
    q2, r2, _ = seqs(d2, K2, 'test'); n2 = min(R13.DUMP_N, len(q2)); qq2 = q2.numpy(); rn2 = r2.numpy(); qn2 = np.where(qq2 >= K2, Ks, qq2)
    A = (Pj['A'] > 0)[:K2, :K2]; tot = 0; empty = 0; sizes = []
    for i in range(n2):
        for l, t in enumerate(R13.DUMP_T):
            h = qq2[i, :t + 1]
            if (h >= K2).any() and (h < K2).sum() < t + 1: continue
            seen = np.zeros(K2, bool); seen[h[h < K2]] = True; idx = np.flatnonzero(~seen)
            if len(idx) < 2: continue
            s, f, last, att = state(qn2[i], rn2[i], t, Ks); _, _, passed = judge(Pj, 1.0, s, f, last, att); passed = passed[:K2]
            om = ~((A[:, idx] & ~passed[:, None]).any(0)); tot += 1; empty += int(not om.any()); sizes.append(int(om.sum()) / len(idx))
    out[f'gate_fallback_{corpus}'] = dict(points=tot, fallback=empty, share=empty / max(tot, 1), mean_open_share=float(np.mean(sizes)))
json.dump(out, open(f'{OUT}/extra.json', 'w'), indent=1); print(json.dumps(out, indent=1))
