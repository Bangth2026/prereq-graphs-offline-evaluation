"""Release 39.0.0 (pre-submission review, tau sensitivity): the decision ladder of r33_ladder.py with the target rule's
tau changed (gain-rule cells do not depend on tau). The source of r33_ladder.py runs with these changes only: TAU (also in
r28_decision) and the output name. Model scores are cached as in release 19.0.0.
Usage: python r39_tau.py <corpus> <sub> <tau>   Output: results_r39/ladder_tau<tau>_<corpus>_s<sub>.json"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__)); TAU = float(sys.argv[3])
s = open(os.path.join(HERE, 'r33_ladder.py')).read()
assert s.count('TAU = 0.65') == 1
s = s.replace('TAU = 0.65', f'TAU = {TAU}\nD8.TAU = {TAU}')
a = "json.dump(out, open(f'{OUT}/ladder_{corpus}_s{sub}.json', 'w'), indent=1)"; assert a in s
s = s.replace(a, f"os.makedirs(f'{{ROOT}}/results_r39', exist_ok=True); json.dump(out, open(f'{{ROOT}}/results_r39/ladder_tau{TAU}_{{corpus}}_s{{sub}}.json', 'w'), indent=1)")
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
exec(compile(s, 'r33_ladder.py (tau %s)' % TAU, 'exec'), {'__name__': '__main__', '__file__': os.path.join(HERE, 'r33_ladder.py')})
