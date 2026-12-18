"""Release 17.0.0 (reviewer report on V6, M4): copies of sim_dbe_mix whose true graph, as given to the tracer, is
reversed (sim_dbe_mixrev) or randomly oriented (sim_dbe_mixrnd, seed 0); logs and world are those of sim_dbe_mix.
Also build sim_pfa_mix for the positive control (M1): python -c "import r25_sim as R; R.gen('sim_pfa_mix')".
Run after: python r20_sim.py world sim_dbe; python r22_sim.py world"""
import os, json, shutil, numpy as np
D = os.path.join(os.environ.get('KT_ROOT', '/home/claude/kt'), 'data')
P = json.load(open(f'{D}/sim_dbe_mix_true.json'))['pairs']; rng = np.random.default_rng(0)
for v, pairs in (('rev', [[b, a] for a, b in P]), ('rnd', [[a, b] if rng.random() < 0.5 else [b, a] for a, b in P])):
    shutil.copy(f'{D}/sim_dbe_mix.parquet', f'{D}/sim_dbe_mix{v}.parquet'); shutil.copy(f'{D}/sim_dbe_mix_world.npz', f'{D}/sim_dbe_mix{v}_world.npz')
    json.dump({'note': f'true graph of sim_dbe_mix, {v} orientation given to the tracer (r31, M4)', 'pairs': pairs}, open(f'{D}/sim_dbe_mix{v}_true.json', 'w'))
