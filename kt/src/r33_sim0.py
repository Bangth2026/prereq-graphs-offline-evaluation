"""Release 19.0.0 (reviewer report on V8, M4.1): a twin of sim_pfa_mix in which prerequisites play no role in learning.
sim_pfa_mix0 is sim_pfa_mix (r25_sim.py) with RHO = 1, so the learning increment no longer depends on the state of the
prerequisites; graph G*, KC parameters, initial mastery, curriculum walk, learners and random streams are those of
sim_pfa_mix. The edge term of G* in this twin, paired by subsample with sim_pfa_mix, gives the CHANGE of the edge term when
the prerequisite effect on learning is switched on, comparable with the paired changes of the corpus-matched controls.
Usage: python r33_sim0.py   (writes data/sim_pfa_mix0.parquet, data/sim_pfa_mix0_world.npz, data/sim_pfa_mix0_true.json)"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r20_sim as S
import r25_sim as R25

NAME = 'sim_pfa_mix0'
if __name__ == '__main__':
    R25.RHO = 1.0
    W = S.load_world('sim_dbe')
    np.savez_compressed(f'{S.DATA}/{NAME}_world.npz', **{k: W[k] for k in ('A', 'g', 's', 'l', 'pi', 'order', 'rank')}, rho=R25.RHO)
    names = W['names']
    json.dump({'note': f'true graph of {NAME} (r33_sim0.py): G* of sim_pfa_mix, without effect on learning',
               'pairs': [(names[i], names[j]) for i, j in zip(*np.nonzero(W['A']))]}, open(f'{S.DATA}/{NAME}_true.json', 'w'))
    L = R25.PFALearners(W, S.N_LOG, 4242, W['K'] / 3)
    Q = np.zeros((S.N_LOG, S.T_LOG), int); Y = np.zeros((S.N_LOG, S.T_LOG), int)
    for t_ in range(S.T_LOG):
        ch = L.walk_choice(); Q[:, t_] = ch; Y[:, t_] = L.step(ch, walk=True)
    df = pd.DataFrame({'user': np.repeat([f'u{u:05d}' for u in range(S.N_LOG)], S.T_LOG), 'kc': Q.ravel(),
                       'kc_name': [names[k] for k in Q.ravel()], 'correct': Y.ravel(), 'order': np.tile(np.arange(S.T_LOG), S.N_LOG)})
    df.to_parquet(f'{S.DATA}/{NAME}.parquet')
    ref = pd.read_parquet(f'{S.DATA}/sim_pfa_mix.parquet')
    print(NAME, 'correct', round(df.correct.mean(), 3), 'sim_pfa_mix', round(ref.correct.mean(), 3), 'same KC sequences', bool((ref.kc.values == df.kc.values).mean() > 0.0), round(float((ref.kc.values == df.kc.values).mean()), 3))
