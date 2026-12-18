"""Release 39.0.0: third queue, the world of Junyi's size (after the fix of r20_sim.load_world)."""
import os, sys, time, subprocess
KT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(KT)
PY = sys.executable; ENV = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
log = open('run_r39_chain3.log', 'a', buffering=1)
def run(args, out=None, env=ENV):
    f = open(out, 'w') if out else subprocess.DEVNULL
    rc = subprocess.run([PY] + args, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    log.write(time.strftime('%m-%d %H:%M ') + f'{" ".join(args)} rc={rc}\n'); return rc
if os.path.exists('jobs_r39_m5a.txt.log'): os.replace('jobs_r39_m5a.txt.log', 'jobs_r39_m5a.txt.log.failed1')
run(['src/r39_runq.py', 'jobs_r39_m5a.txt', '2'])
for s in (0, 1): run(['src/r39_simsub.py', 'sim_junyi_mix', str(s)], out=f'results_r39_simsub_sim_junyi_mix_s{s}.log', env={**ENV, 'NT': '2'})
log.write('CHAIN3 DONE\n')
