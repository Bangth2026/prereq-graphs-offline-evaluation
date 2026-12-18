"""Release 20: are the cross-KC effects implied by a logistic judge real?  PFA (alpha = 0) and PA-PFA (alpha = 1, with the
transition-built graph of r34_graph_test.py) are fitted on every first-attempt-or-later answer OUTSIDE the random-order
problem sets, with features computed from each student's whole chronological history.  They are then applied to the
answers inside the random-order sets, and the model-implied order effect of each causal pair is computed with exactly
the estimator of r34_order_effects.py, with predicted probabilities in place of answers.  Comparing implied with causal
effects tests, on real learners, the transfer that a judge credits.
Usage: python r34_judge_test.py a09 <csv> | a12 <parquet> [s]"""
import sys, os, json, itertools, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/results_r34'
tag, path = sys.argv[1], sys.argv[2]; S = int(sys.argv[3]) if len(sys.argv) > 3 else 10
if tag == 'a09':
    d = pd.read_csv(path, low_memory=False, encoding='latin-1'); d['t'] = d['order_id']
else:
    d = pd.read_parquet(path); d['t'] = pd.to_datetime(d['start_time'], errors='coerce')
d = d[(d['original'] == 1) & d['skill_id'].notna()].copy()
d['skill_id'] = d['skill_id'].astype(str).str.split('_').str[0]; d['correct'] = (d['correct'] >= 1).astype(int)
d['rand'] = d['type'].astype(str).str.startswith('Random')
d = d.sort_values(['user_id', 't']).drop_duplicates(['user_id', 'sequence_id', 'problem_id']).reset_index(drop=True)
# --- the transition-built graph (as in r34_graph_test.py)
L = d[~d.rand].drop_duplicates(['user_id', 'skill_id']).copy(); L['nxt'] = L.groupby('user_id')['skill_id'].shift(-1)
cnt = L.dropna(subset=['nxt']).groupby(['skill_id', 'nxt']).size(); pre = {}
for (a, b), c in cnt.items():
    if a == b or c < S: continue
    if cnt.get((b, a), 0) > c or (cnt.get((b, a), 0) == c and str(b) < str(a)): continue
    pre.setdefault(b, set()).add(a)
# --- PFA / PA-PFA features from each student's whole history
K = {k: i for i, k in enumerate(sorted(d.skill_id.unique()))}; nK = len(K)
n = len(d); s_k = np.zeros(n); f_k = np.zeros(n); Sg = np.zeros(n); Fg = np.zeros(n); ppass = np.zeros(n); patt = np.zeros(n)
for u, idx in d.groupby('user_id').indices.items():
    sk, fk, last2 = {}, {}, {}; S_ = F_ = 0
    for i in idx:
        k = d.skill_id.iat[i]; s_k[i] = sk.get(k, 0); f_k[i] = fk.get(k, 0); Sg[i] = S_; Fg[i] = F_
        P = pre.get(k)
        if P:
            ppass[i] = sum(1 for j in P if last2.get(j, (0, 0)) == (1, 1)) / len(P); patt[i] = sum(1 for j in P if j in sk or j in fk) / len(P)
        c = d.correct.iat[i]
        if c: sk[k] = sk.get(k, 0) + 1; S_ += 1
        else: fk[k] = fk.get(k, 0) + 1; F_ += 1
        last2[k] = (last2.get(k, (0, 0))[1], c)
kc = d.skill_id.map(K).values; rows = np.arange(n)
def X(alpha):
    blocks = [sp.csr_matrix((np.ones(n), (rows, kc)), shape=(n, nK)), sp.csr_matrix((np.log1p(s_k), (rows, kc)), shape=(n, nK)),
              sp.csr_matrix((np.log1p(f_k), (rows, kc)), shape=(n, nK)),
              sp.csr_matrix(np.c_[np.log1p(Sg), np.log1p(Fg), (Sg + 1) / (Sg + Fg + 2)] + 0.0)]
    if alpha: blocks.append(sp.csr_matrix(np.c_[ppass, patt]))
    return sp.hstack(blocks).tocsr()
tr = ~d.rand.values; out = {}
P_hat = {}
for alpha in (0, 1):
    Xa = X(alpha); m = LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs'); m.fit(Xa[tr], d.correct.values[tr])
    P_hat[alpha] = m.predict_proba(Xa)[:, 1]
    if alpha: out['eta_pass'], out['eta_att'] = float(m.coef_[0][-2]), float(m.coef_[0][-1])
# --- implied order effects inside random sets, same estimator as r34_order_effects.py
r = d[d.rand].copy(); r['pos'] = r.groupby(['sequence_id', 'user_id']).cumcount(); r['p0'] = P_hat[0][r.index]; r['p1'] = P_hat[1][r.index]
F = r.loc[r.groupby(['sequence_id', 'user_id', 'skill_id'])['pos'].idxmin()]
F[['sequence_id', 'user_id', 'skill_id', 'pos', 'correct', 'p0', 'p1']].to_parquet(f'{OUT}/firsts_pred_{tag}.parquet')
json.dump({b: sorted(a) for b, a in pre.items()}, open(f'{OUT}/graph_{tag}_s{S}.json', 'w'))
C = pd.read_parquet(f'{OUT}/order_pairs_{tag}.parquet'); C['a'] = C['a'].astype(str); C['b'] = C['b'].astype(str)
res = []
for sid, g in F.groupby('sequence_id'):
    if g.user_id.nunique() < 60 or g.skill_id.nunique() < 2: continue
    Pp = g.pivot_table(index='user_id', columns='skill_id', values='pos')
    Y = {c: g.pivot_table(index='user_id', columns='skill_id', values=c) for c in ('correct', 'p0', 'p1')}
    for a, b in itertools.permutations(Pp.columns, 2):
        msk = Pp[a].notna() & Pp[b].notna()
        if msk.sum() < 40: continue
        before = (Pp.loc[msk, a] < Pp.loc[msk, b]).values; pb = Pp.loc[msk, b].values; eff = {}
        for c in ('correct', 'p0', 'p1'):
            y = Y[c].loc[msk, b].values.astype(float); num = wsum = 0.0
            for k in np.unique(pb):
                s_ = pb == k; y1, y0 = y[s_ & before], y[s_ & ~before]
                if len(y1) < 2 or len(y0) < 2: continue
                wk = len(y1) * len(y0) / (len(y1) + len(y0)); num += wk * (y1.mean() - y0.mean()); wsum += wk
            eff[c] = num / wsum if wsum else np.nan
        res.append((sid, a, b, int(msk.sum()), eff['correct'], eff['p0'], eff['p1'], b in pre and a in pre[b]))
R = pd.DataFrame(res, columns=['set', 'a', 'b', 'n', 'causal', 'pfa', 'papfa', 'forward']).dropna()
R = R.merge(C[['set', 'a', 'b', 'se']], on=['set', 'a', 'b'], how='inner')
w = 1 / R.se ** 2
def wm(x, m=None): m = np.ones(len(R), bool) if m is None else m; return float((w[m] * x[m]).sum() / w[m].sum())
fw = R.forward.values
tau2 = max(0.0, float(np.average((R.causal - wm(R.causal)) ** 2, weights=w) - np.average(R.se ** 2, weights=w)))
out.update(tag=tag, s=S, pairs=int(len(R)), forward=int(fw.sum()),
           causal_forward=wm(R.causal, fw), causal_other=wm(R.causal, ~fw),
           papfa_forward=wm(R.papfa, fw), papfa_other=wm(R.papfa, ~fw), pfa_forward=wm(R.pfa, fw), pfa_other=wm(R.pfa, ~fw),
           causal_true_sd=float(np.sqrt(tau2)), papfa_sd=float(np.sqrt(np.average((R.papfa - wm(R.papfa)) ** 2, weights=w))),
           slope_causal_on_papfa=float(np.polyfit(R.papfa, R.causal, 1, w=np.sqrt(w))[0]),
           corr_causal_papfa=float(np.corrcoef(R.causal, R.papfa)[0, 1]), corr_causal_pfa=float(np.corrcoef(R.causal, R.pfa)[0, 1]))
R.to_parquet(f'{OUT}/judge_pairs_{tag}.parquet'); json.dump(out, open(f'{OUT}/judge_test_{tag}_s{S}.json', 'w'), indent=1); print(json.dumps(out))
