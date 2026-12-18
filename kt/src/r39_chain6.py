"""Release 39.x: GKT on DBE-KT22 (subsample 0), minimal tuning: learning rates 0.001, 0.005, 0.01 beside the archived
0.002 runs (runs_r32/gkt, copied), then two more seeds at the chosen rate, then the analysis. One worker."""
import os, sys, time, subprocess
KT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(KT)
PY = sys.executable; ENV = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
log = open('run_r39_chain6.log', 'a', buffering=1)
def run(args, out=None):
    f = open(out, 'w') if out else subprocess.DEVNULL
    rc = subprocess.run([PY] + args, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
    log.write(time.strftime('%m-%d %H:%M ') + f'{" ".join(args)} rc={rc}\n'); return rc
run(['src/r39_runq.py', 'jobs_r39_g2s.txt', '1'])
if run(['src/r39_m2.py', 'select', 'gkt']) == 0: run(['src/r39_runq.py', 'jobs_r39_g2b.txt', '1'])
run(['src/r39_m2.py', 'analyse', 'gkt'], out='results_r39_m2_gkt.log')
log.write('CHAIN6 DONE\n')
