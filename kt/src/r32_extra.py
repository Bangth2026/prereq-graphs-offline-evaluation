"""Release 18.0.0: how much of GKT's own-KC gain and success prediction varies over KCs and how much over learners
(DBE-KT22, 50%, subsample 0; decision positions of r13 DUMP_T). Output: results_r32/extra.json"""
import os, json, numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r32'
res = {}
for c in ('gkt_empty', 'gkt_auth', 'gkt_authdp'):
    for rep in range(3):
        z = np.load(f'{OUT}/gkt_scores_dbe_{c}_{rep}.npz'); d = {}
        for nm, X in (('D', z['D']), ('P', z['P'])):
            kc_sd, lr_sd, share = [], [], []
            for l in range(X.shape[1]):
                x = X[:, l, :]; x = x[~np.isnan(x[:, 0])]
                if len(x) < 5: continue
                kc_sd.append(float(np.std(x.mean(0)))); lr_sd.append(float(np.mean(np.std(x, 0))))
                tot = np.var(x); share.append(float(np.var(np.broadcast_to(x.mean(0), x.shape)) / tot))
            d[nm] = dict(sd_over_kcs_first=kc_sd[0], sd_over_learners_first=lr_sd[0], kc_share_mean=float(np.mean(share)), kc_share_by_position=share)
        res[f'{c}|{rep}'] = d
summ = {}
for c in ('gkt_empty', 'gkt_auth', 'gkt_authdp'):
    for nm in ('D', 'P'):
        summ[f'{c}|{nm}'] = {k: float(np.mean([res[f'{c}|{r}'][nm][k] for r in range(3)])) for k in ('sd_over_kcs_first', 'sd_over_learners_first', 'kc_share_mean')}
json.dump(dict(per_model=res, summary=summ), open(f'{OUT}/extra.json', 'w'), indent=1)
for k, v in summ.items(): print(k, {a: round(b, 3) for a, b in v.items()})
