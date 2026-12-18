"""Release 39.x: the world of Junyi's size, training subsample 1, after r39_chain6.py (GKT tuning) finishes."""
import os, sys, time, subprocess
KT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(KT)
PY = sys.executable; ENV = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
log = open('run_r39_chain7.log', 'a', buffering=1)
def run(args, out=None, env=ENV):
    f = open(out, 'w') if out else subprocess.DEVNULL
    rc = subprocess.run([PY] + args, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    log.write(time.strftime('%m-%d %H:%M ') + f'{" ".join(args)} rc={rc}\n'); return rc
while 'CHAIN6 DONE' not in (open('run_r39_chain6.log').read() if os.path.exists('run_r39_chain6.log') else ''): time.sleep(300)
run(['src/r39_runq.py', 'jobs_r39_m5a1.txt', '2'])
run(['src/r39_simsub.py', 'sim_junyi_mix', '1'], out='results_r39_simsub_sim_junyi_mix_s1.log', env={**ENV, 'NT': '2'})
log.write('CHAIN7 DONE\n')
