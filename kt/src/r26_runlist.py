"""Release 12.0.0: list of the training runs of this release (results_r26/run_list_r26.csv), same columns as
results_r24/run_list_r24.csv."""
import os, glob, json, csv
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for d in ('runs_r26/repro', 'runs_r26/cf/cf0', 'runs_r26/cf/cf1', 'runs_r26/cf/cf2', 'runs_r26/cf/cf3', 'runs_r26/cf/cf4', 'runs_r26/cmpc', 'runs_r26/dec', 'runs_r26_sim', 'runs_r26_sim/repro'):
    for p in sorted(glob.glob(f'{ROOT}/{d}/*.json')):
        j = json.load(open(p))
        rows.append(dict(dir=d, data=j['data'], frac=j['frac'], sub=j['sub'], rep=j.get('rep', 0), seed=j['seed'], cond=j['cond'],
                         split=j.get('split', 1), fold=j.get('fold', ''), steps=j['steps'], test_auc=j['test_auc'], test_auc_first=j['test_auc_first'],
                         secs=round(j.get('secs', j.get('secs_total', 0)))))
with open(f'{ROOT}/results_r26/run_list_r26.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), 'runs;', {d: sum(r['dir'] == d for r in rows) for d in sorted({r['dir'] for r in rows})})
