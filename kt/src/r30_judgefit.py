"""Release 16.0.0 (reviewer report on V5, P5.1): held-out quality of the Junyi judges on the test learners: first-attempt
AUC and mean log-likelihood of PA-PFA with the map at alpha = 0 and 1 (the judge's coefficients, fitted on all training
learners, with the prerequisite terms scaled by alpha), and of the neural judge (its prediction file).
Output: results_r30/judge_fit.json"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score
from r5_controls import load
import r26_papfa as PA
from train import seqs
ROOT = os.environ.get('KT_ROOT', '/home/claude/kt'); OUT = f'{ROOT}/results_r30'; os.makedirs(OUT, exist_ok=True)
P = dict(np.load(f'{ROOT}/results_r26/papfa_map.npz')); K = len(P['beta'])
full = load('junyi', 1.0, 0); sq, sr, _ = seqs(full, int(full.kc.max()) + 1, 'test')
X = PA.features(sq.numpy(), sr.numpy(), K, P['A']); D = PA.design(X, K, True); y = X[:, 8].astype(int); fa = X[:, 7] > 0
res = {}
for a in (0.0, 1.0):
    z = D @ np.concatenate([P['beta'], P['gam'], P['rho'], P['w'], a * P['eta']]) + float(P['b0']); p = np.clip(1 / (1 + np.exp(-z)), 1e-6, 1 - 1e-6)
    ll = y * np.log(p) + (1 - y) * np.log(1 - p)
    res[f'papfa_{int(a)}'] = dict(auc_first=float(roc_auc_score(y[fa], p[fa])), ll_first=float(ll[fa].mean()), auc_all=float(roc_auc_score(y, p)), ll_all=float(ll.mean()), n_first=int(fa.sum()))
z = np.load(f'{ROOT}/runs_r29/judge/junyi__f75__s0__empty__steps_pred.npz'); m = z['new'].astype(bool); p = np.clip(z['p'].astype(float), 1e-6, 1 - 1e-6); yy = z['y'].astype(int)
ll = yy * np.log(p) + (1 - yy) * np.log(1 - p)
res['neural'] = dict(auc_first=float(roc_auc_score(yy[m], p[m])), ll_first=float(ll[m].mean()), auc_all=float(roc_auc_score(yy, p)), ll_all=float(ll.mean()), n_first=int(m.sum()))
res['note'] = 'PA-PFA coefficients from results_r26/papfa_map.npz, fitted on every interaction of all Junyi training learners (including the decision models\' subsample); the neural judge was trained on the training learners outside that subsample.'
json.dump(res, open(f'{OUT}/judge_fit.json', 'w'), indent=1); print(json.dumps(res, indent=1))
