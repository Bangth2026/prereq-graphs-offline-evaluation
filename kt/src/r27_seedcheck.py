"""Release 13.0.0 (reviewer report on V1, minor 1): the 100% gain of the support graph per corpus and seed, recomputed
from the run files with the condition, corpus, fraction and seed read from INSIDE each json (not from file names), and a
check that every file name agrees with its contents. Output: results_r27/seeds100_check.json"""
import os, glob, json, collections, numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{REPO}/results_r27'
R = collections.defaultdict(dict); mism = []
for p in glob.glob(f'{REPO}/runs_r*/**/*__f100__*.json', recursive=True):
    d = json.load(open(p))
    if d.get('budget') != 'steps' or d.get('cond') not in ('empty', 'support') or d.get('frac') != 1.0 or 'test_auc_first' not in d: continue
    if 'split' in d or 'fold' in d or '/repro' in p: continue
    n = os.path.basename(p)
    if f"__{d['cond']}__" not in n or not n.startswith(d['data'] + '__') or (d.get('rep', 0) and f"__rep{d['rep']}__" not in n): mism.append(p)
    R[(d['data'], d.get('rep', 0))][d['cond']] = (d['test_auc_first'], d['seed'], p.replace(REPO + '/', ''))
out = {'name_content_mismatches': mism, 'per_corpus': {}}
seeds = collections.defaultdict(list)
for (c, rep), v in sorted(R.items()):
    if 'empty' in v and 'support' in v:
        g = v['support'][0] - v['empty'][0]; seeds[rep].append(g)
        out['per_corpus'][f'{c}|rep{rep}'] = dict(gain=round(g, 5), seed_support=v['support'][1], seed_empty=v['empty'][1], files=[v['support'][2], v['empty'][2]])
out['seed_means'] = {str(k): dict(mean=round(float(np.mean(x)), 5), n=len(x)) for k, x in seeds.items()}
json.dump(out, open(f'{OUT}/seeds100_check.json', 'w'), indent=1)
print(json.dumps(out['seed_means']), len(mism))
for k, v in out['per_corpus'].items(): print(k, v['gain'], v['seed_support'], v['seed_empty'])
