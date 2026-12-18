"""Release 39.0.0 (pre-submission review, M5b): the positive control of the decision ladder on further training
subsamples of the simulated worlds. Runs the source of r30_simdec.py (sim_dbe_mix) or r31_simdec.py (sim_pfa_mix) with these changes only: the decision models, the neural judge and
the degree-preserving rewiring use training subsample SUB (runs_r39/*), and outputs go to results_r39.
Usage: python r39_simsub.py sim_dbe_mix|sim_pfa_mix SUB   Output: results_r39/simdec_<world>_s<SUB>.json"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W = sys.argv[1]; SUB = int(sys.argv[2]); HERE = os.path.dirname(os.path.abspath(__file__))
# GKT decision models are left out on the extra subsamples (memory and time on the machine used); subsample 0 is
# re-run the same way so that the subsamples are compared on the same contrasts (probe and anchored model).
SRC = {'sim_dbe_mix': 'r30_simdec.py', 'sim_pfa_mix': 'r31_simdec.py', 'sim_junyi_mix': 'r30_simdec.py'}[W]
s = open(os.path.join(HERE, SRC)).read()
if W == 'sim_junyi_mix':   # the all-or-none world of Junyi's size (r20_sim.py sim_junyi, r22_sim.py sim_junyi_mix)
    for a_, b_ in (("C = 'sim_dbe_mix'", "C = 'sim_junyi_mix'"), ("S.load_world('sim_dbe')", "S.load_world('sim_junyi')"),
                   # KCs never visited in the log have no name in the corpus; the corpus KC index is the world KC index
                   ("perm = np.array([W['names'].index(nm) for nm in names])", "perm = np.array([W['names'].index(nm) if nm != '__none__' else k for k, nm in enumerate(names)])")):
        assert a_ in s, a_; s = s.replace(a_, b_)
rep = [
    ("OUT = f'{ROOT}/results_r30'", "OUT = f'{ROOT}/results_r39'"), ("OUT = f'{ROOT}/results_r31'", "OUT = f'{ROOT}/results_r39'"),
    ("OUT = f'{ROOT}/results_r32'", "OUT = f'{ROOT}/results_r39'"),
    ("D8.CACHE = f'{ROOT}/results_r30/dec_scores'", f"D8.CACHE = f'{{ROOT}}/results_r39/dec_scores_s{SUB}'"),
    ("D8.CACHE = f'{ROOT}/results_r31/dec_scores'", f"D8.CACHE = f'{{ROOT}}/results_r39/dec_scores_s{SUB}'"),
    ("D8.CACHE = f'{OUT}/dec_scores'", f"D8.CACHE = f'{{OUT}}/dec_scores_s{SUB}'"),
    ("DIRS = ('runs_r30/simdec',)", "DIRS = ('runs_r39/simdec', 'runs_r30/simdec')"), ("DIRS = ('runs_r31/simdec',)", "DIRS = ('runs_r39/simdec', 'runs_r31/simdec')"),
    ("df = load(C, FR, 0)", f"df = load(C, FR, {SUB})"),
    ("runs_r30/judge/{C}__f75__s0__", f"runs_r{39 if (SUB or W == "sim_junyi_mix") else 30}/judge/{{C}}__f75__s{SUB}__"), ("runs_r31/judge/{C}__f75__s0__", f"runs_r{39 if SUB else 31}/judge/{{C}}__f75__s{SUB}__"),
    ("rewire(Gs, seed=1000)", f"rewire(Gs, seed={1000 + SUB})"),
    ('runs_r32/gkt/{corpus}__f25__s0__', f'runs_r39/gkt/{{corpus}}__f25__s{SUB}__'),
    ("rewire(A, seed=1000)[0]", f"rewire(A, seed={1000 + SUB})[0]"),
    ("cp = f\"{OUT}/gkt_scores_{tag}.npz\"", f"cp = f\"{{OUT}}/dec_scores_s{SUB}/gkt_scores_{{tag}}.npz\""),
    ("json.dump(out, open(f'{OUT}/simdec.json', 'w'), indent=1)", f"json.dump(out, open(f'{{OUT}}/simdec_{{C}}_s{SUB}.json', 'w'), indent=1)"),
    ("json.dump(out, open(f'{OUT}/simdec_pfa.json', 'w'), indent=1)", f"json.dump(out, open(f'{{OUT}}/simdec_{{C}}_s{SUB}.json', 'w'), indent=1)"),
    ("json.dump(out, open(f'{OUT}/simdec_gkt_{C}.json', 'w'), indent=1)", f"json.dump(out, open(f'{{OUT}}/simdec_{{C}}_s{SUB}.json', 'w'), indent=1)"),
]
if os.environ.get('GSDUMP'):   # also write the per-learner loss sums of every policy (design analysis, r39_design.py)
    _g = "GS = {k_: np.bincount(gi, weights=v, minlength=NG) for k_, v in Q.items()}"
    rep.append((_g, _g + f"; np.savez_compressed(f'{{OUT}}/gs_{{C}}_s{SUB}_{{jn}}_{{rule}}.npz', cnt=cnt, **{{f'{{k[0][0]}}|{{k[0][1]}}|{{k[1]}}': v for k, v in GS.items()}})"))
done = []
for a, b in rep:
    if a in s: s = s.replace(a, b); done.append(a)
need = ["df = load(C, FR, 0)", "DIRS = ("]
assert "df = load(C, FR, 0)" in done, 'subsample not patched'
assert any(x.startswith('runs_r3') and 'judge' in x for x in done), 'judge not patched'
assert any('json.dump' in x for x in done), 'output not patched'
# decision-model paths: subsample SUB instead of 0
import r28_decision as D8
def path_of(corpus, frac, cond, rep_, dirs):
    tag = f'{corpus}__f{int(frac * 100)}__s{SUB}__{cond}' + (f'__rep{rep_}' if rep_ else '') + '__steps'
    for d in dirs:
        if os.path.exists(f'{D8.ROOT}/{d}/{tag}.pt'): return f'{D8.ROOT}/{d}/{tag}', tag
    raise FileNotFoundError(tag)
D8.path_of = path_of
os.makedirs(os.path.join(os.environ.get('KT_ROOT', '/home/claude/kt'), 'results_r39', f'dec_scores_s{SUB}'), exist_ok=True)
print('patched:', len(done), 'replacements')
exec(compile(s, SRC + f' (sub {SUB})', 'exec'), {'__name__': '__main__', '__file__': os.path.join(HERE, SRC)})
