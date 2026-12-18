"""Release 39.0.0: second job queue in Python (Git Bash forks fail under memory pressure on the machine used).
Waits for the M2 grid, then: M2 ensemble seeds and analysis, Junyi preprocessing, tau sensitivity, the world of Junyi's size.
Usage: python src/r39_chain2.py   (log: run_r39_chain2.log)"""
import os, sys, time, subprocess
KT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(KT)
PY = sys.executable; ENV = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
log = open('run_r39_chain2.log', 'a', buffering=1)
def say(m): log.write(time.strftime('%m-%d %H:%M ') + m + '\n')
def run(args, out=None, cwd=KT, env=ENV):
    f = open(out, 'w') if out else subprocess.DEVNULL
    rc = subprocess.run([PY] + args, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    say(f'{" ".join(args)} rc={rc}'); return rc
def done_m2a():
    try: return 'ALL DONE' in open('jobs_r39_m2a.txt.log').read()
    except OSError: return False
run(['src/r39_runq.py', 'jobs_r39_m2a.txt', '2'])
say('m2a done')
if run(['src/r39_m2.py', 'select']) == 0: run(['src/r39_runq.py', 'jobs_r39_m2b.txt', '2'])
run(['src/r39_m2.py', 'analyse'], out='results_r39_m2.log')
if not os.path.exists('data/junyi.parquet'): run(['prep_junyi_lowmem.py'], out='prep_junyi.log', cwd=os.path.join(KT, 'src'))
for c in ('dbe_kt22', 'junyi'):
    for s in (0, 1):
        for t in ('0.55', '0.75'):
            if not os.path.exists(f'results_r39/ladder_tau{t}_{c}_s{s}.json'):
                run(['src/r39_tau.py', c, str(s), t], out=f'results_r39_tau_{c}_s{s}_{t}.log', env={**ENV, 'NT': '2'})
if run(['r20_sim.py', 'world', 'sim_junyi'], out='world_junyi.log', cwd=os.path.join(KT, 'src')) == 0:
    run(['r22_sim.py', 'world'], out='world_junyi_mix.log', cwd=os.path.join(KT, 'src'))
    run(['src/r39_runq.py', 'jobs_r39_m5a.txt', '2'])
    for s in (0, 1): run(['src/r39_simsub.py', 'sim_junyi_mix', str(s)], out=f'results_r39_simsub_sim_junyi_mix_s{s}.log', env={**ENV, 'NT': '2'})
say('CHAIN2 DONE')
