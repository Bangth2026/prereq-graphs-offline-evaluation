"""Release 18.0.0: the positive control of the decision ladder (r30_simdec.py for sim_dbe_mix, r31_simdec.py for
sim_pfa_mix) with a third family of decision models, GKT (Nakagawa et al. 2019) given no edges, the true graph G* or its
rewiring (three seeds each; runs_r32/gkt). The source of the original script is run with these changes only.
Usage: python r32_simworld.py sim_dbe_mix|sim_pfa_mix   Output: results_r32/simdec_gkt_<world>.json"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W = sys.argv[1]; SRC = {'sim_dbe_mix': 'r30_simdec.py', 'sim_pfa_mix': 'r31_simdec.py'}[W]
s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), SRC)).read()
s = s.replace("FAMS = {'probe'", "FAMS = {'gkt': {'gkt_empty': 3, 'gkt_auth': 3, 'gkt_authdp': 3}, 'probe'")
s = s.replace("gl = GATES if key[0] in ('empty', 'anc_empty', 'reference')", "gl = GATES if key[0] in ('empty', 'anc_empty', 'reference', 'gkt_empty')")
s = s.replace("OUT = f'{ROOT}/results_r30'", "OUT = f'{ROOT}/results_r32'").replace("OUT = f'{ROOT}/results_r31'", "OUT = f'{ROOT}/results_r32'")
s = s.replace("json.dump(out, open(f'{OUT}/simdec.json', 'w'), indent=1)", "json.dump(out, open(f'{OUT}/simdec_gkt_{C}.json', 'w'), indent=1)")
s = s.replace("json.dump(out, open(f'{OUT}/simdec_pfa.json', 'w'), indent=1)", "json.dump(out, open(f'{OUT}/simdec_gkt_{C}.json', 'w'), indent=1)")
hook = '''
import r32_gkt as G32
_ms = D8.model_scores
def _model_scores(corpus, frac, cond, rep, q, r, K, n, dirs):
    if not cond.startswith('gkt_'): return _ms(corpus, frac, cond, rep, q, r, K, n, dirs)
    base = f"{ROOT}/runs_r32/gkt/{corpus}__f25__s0__{cond}" + (f"__rep{rep}" if rep else "") + "__steps"; tag = base.split('/')[-1]
    cp = f"{OUT}/gkt_scores_{tag}.npz"
    if os.path.exists(cp): z = np.load(cp); return z['P'], z['D'], tag, base
    full = load(corpus, 1.0, 0)
    A = np.zeros((K, K), np.float32) if cond == 'gkt_empty' else G32.auth_graph(corpus, full, K)
    if cond == 'gkt_authdp': A = rewire(A, seed=1000)[0].astype(np.float32)
    m = G32.load_gkt(base, A); P_, D_ = G32.gkt_scores(m, q, r, K, n); np.savez_compressed(cp, P=P_, D=D_); return P_, D_, tag, base
D8.model_scores = _model_scores
'''
s = s.replace("\ndef main():", hook + "\ndef main():", 1)
s = s.replace("D8.CACHE = f'{OUT}/dec_scores'", "D8.CACHE = f'{ROOT}/" + ('results_r30' if W == 'sim_dbe_mix' else 'results_r31') + "/dec_scores'")
exec(compile(s, SRC, 'exec'))
