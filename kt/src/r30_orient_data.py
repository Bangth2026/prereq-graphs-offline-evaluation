"""Release 16.0.0 (reviewer report on V5, P4): copies of the calibrated free form of the learning-level control with the
DBE-KT22 relations reversed (dbe_kt22_bkc_freerev) and oriented at random (dbe_kt22_bkc_freernd, seed 0). The answers are
those of dbe_kt22_bkc_free (they do not depend on the graph in the free form); only the graph given to the tracer differs.
Run after r29_bktcal.py. Also rebuild the simulated worlds before r30_simdec.py: python r20_sim.py world sim_dbe; python r22_sim.py world"""
import os, json, shutil, numpy as np
D = os.path.join(os.environ.get('KT_ROOT', '/home/claude/kt'), 'data')
P = json.load(open(f'{D}/dbe_kt22_bkc_free_true.json'))['pairs']; rng = np.random.default_rng(0)
for v, pairs in (('rev', [[b, a] for a, b in P]), ('rnd', [[a, b] if rng.random() < 0.5 else [b, a] for a, b in P])):
    shutil.copy(f'{D}/dbe_kt22_bkc_free.parquet', f'{D}/dbe_kt22_bkc_free{v}.parquet')
    json.dump({'note': f'DBE-KT22 relations, {v} orientation (r30, reviewer P4)', 'pairs': pairs}, open(f'{D}/dbe_kt22_bkc_free{v}_true.json', 'w'))
