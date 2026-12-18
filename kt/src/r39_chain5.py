"""Release 39.x: GKT on DBE-KT22 with minimal tuning (four learning rates per input, chosen by validation AUC) and
three-seed ensembles at the chosen rate; one worker (GKT runs do not fit in memory in parallel). Starts after r39_chain4.py."""
import os, sys, time, subprocess
KT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(KT)
PY = sys.executable; ENV = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
log = open('run_r39_chain5.log', 'a', buffering=1)
def run(args, out=None):
    f = open(out, 'w') if out else subprocess.DEVNULL
    rc = subprocess.run([PY] + args, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
    log.write(time.strftime('%m-%d %H:%M ') + f'{" ".join(args)} rc={rc}\n'); return rc
while 'CHAIN4 DONE' not in (open('run_r39_chain4.log').read() if os.path.exists('run_r39_chain4.log') else ''): time.sleep(120)
run(['src/r39_runq.py', 'jobs_r39_g2a.txt', '1'])
if run(['src/r39_m2.py', 'select', 'gkt']) == 0: run(['src/r39_runq.py', 'jobs_r39_g2b.txt', '1'])
run(['src/r39_m2.py', 'analyse', 'gkt'], out='results_r39_m2_gkt.log')
log.write('CHAIN5 DONE\n')
