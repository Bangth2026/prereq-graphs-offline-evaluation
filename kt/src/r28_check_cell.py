"""Release 14.0.0 (reviewer report on V2, M3): independent recomputation of the gain-rule shortfall under the easy gate
for every decision model, written without the code paths of r27_decision.py except the PA-PFA judge (r26_papfa_dec.judge):
the training proportions correct, the passed states, the open sets of the map gate and the easy sets are recomputed here
from the parquet file. Also reports, per input, the overlap of the easy set with the KCs the model's gain rule prefers.
Output: results_r28/check_easy_cell.json"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r26_papfa_dec import judge
from r5_controls import load
import r13_controls as R13
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r28'; os.makedirs(OUT, exist_ok=True)
Pz = np.load(f'{ROOT}/results_r26/papfa_map.npz'); P = {k: Pz[k] for k in Pz.files}; P['b0'] = float(P['b0'])
df = load('junyi', 0.25, 0); K = int(df.kc.max()) + 1; Ks = len(P['beta'])
tr = df[df.split == 'train']; rate = tr.groupby('kc').correct.mean().reindex(range(K)).fillna(tr.correct.mean()).values
te = df[df.split == 'test']; seqs = [(g.kc.values[:200], g.correct.values[:200]) for _, g in te.groupby('user', sort=False) if len(g) >= 2][:400]
A = (P['A'] > 0)[:K, :K]
conds = ('empty', 'support_emb', 'dp_emb', 'map_emb', 'map_dp_emb')
S = {}
for c in conds:
    for r in range(3):
        tag = f'junyi__f25__s0__{c}' + (f'__rep{r}' if r else '') + '__steps'; S[(c, r)] = np.load(f'{ROOT}/results_r27/dec_scores/{tag}.npz')['D']
out = {}
for alpha in (0.0, 1.0, 6.0):
    res = {f'{c}|{r}': {'none': [], 'easy': []} for c in conds for r in range(3)}; ov = {c: [] for c in conds}
    for i, (q, y) in enumerate(seqs):
        for l, t in enumerate(R13.DUMP_T):
            if t + 1 >= len(q): continue
            s_ = np.zeros(Ks); f_ = np.zeros(Ks); last = np.zeros((Ks, 2), int); att = np.zeros(Ks, bool)
            for k, yy in zip(q[:t + 1], y[:t + 1]):
                s_[k] += yy; f_[k] += 1 - yy; last[k] = (last[k, 1], yy); att[k] = True
            cand = np.flatnonzero(~att[:K])
            if len(cand) < 2 or any(np.isnan(S[(c, 0)][i, l, 0]) for c in conds): continue
            p, V, passed = judge(P, alpha, s_, f_, last, att); V = V[:K]; passed = passed[:K]
            openm = ~((A[:, cand] & ~passed[:, None]).any(0)); m_ = int(openm.sum()) if openm.any() else len(cand)
            easy = cand[np.argsort(-rate[cand], kind='stable')[:m_]]
            for c in conds:
                for r in range(3):
                    D = S[(c, r)][i, l]
                    res[f'{c}|{r}']['none'].append(V[cand].max() - V[cand[np.argmax(D[cand])]])
                    res[f'{c}|{r}']['easy'].append(V[cand].max() - V[easy[np.argmax(D[easy])]])
                top = cand[np.argsort(-S[(c, 0)][i, l, cand])[:m_]]; ov[c].append(len(set(top) & set(easy)) / m_)
    out[f'alpha_{alpha:g}'] = {k: {g: float(np.mean(v)) for g, v in x.items()} for k, x in res.items()}
    out[f'alpha_{alpha:g}']['overlap_top_gain_with_easy'] = {c: float(np.mean(v)) for c, v in ov.items()}
    print(alpha, {k: (round(v['none'], 4), round(v['easy'], 4)) for k, v in out[f'alpha_{alpha:g}'].items() if '|' in k}, out[f'alpha_{alpha:g}']['overlap_top_gain_with_easy'], flush=True)
stored = json.load(open(f'{ROOT}/results_r27/decision_ladder_junyi.json'))
out['max_abs_diff_vs_r27'] = max(abs(out[f'alpha_{a}'][f'{c}|{r}'][g] - stored[f'alpha_{a}']['all']['gain']['means'][f'{c}|{g}|{r}']) for a in ('0', '1', '6') for c in conds for r in range(3) for g in ('none', 'easy'))
print('max abs diff', out['max_abs_diff_vs_r27']); json.dump(out, open(f'{OUT}/check_easy_cell.json', 'w'), indent=1)
