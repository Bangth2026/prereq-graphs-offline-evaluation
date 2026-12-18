"""Release 39.0.0: run a job list in parallel, one CPU thread per job (NT=1). Usage: python src/r39_runq.py jobs.txt N
Each line is '<script> <args>' relative to src/; output dirs relative to kt/. Skips jobs whose run JSON exists."""
import sys, os, subprocess, time, shlex
from concurrent.futures import ThreadPoolExecutor
KT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
jobs = [l.strip() for l in open(sys.argv[1]) if l.strip()]; N = int(sys.argv[2])
log = open(os.path.join(KT, sys.argv[1] + '.log'), 'a', buffering=1)
def done(a):
    g = lambda k: a[a.index(k) + 1] if k in a else None
    rep = int(g('--rep') or 0)
    tag = f"{g('--data')}__f{int(round(float(g('--frac')) * 100))}__s{g('--sub')}__{g('--cond')}" + (f"__rep{rep}" if rep else '') + ('' if g('--lr') is None or abs(float(g('--lr')) - 2e-3) < 1e-12 else f"__lr{float(g('--lr')):g}") + "__steps"
    return os.path.exists(os.path.join(KT, g('--out'), tag + '.json'))
def run(j):
    a = shlex.split(j); t = time.time()
    if done(a): return
    a = [x if not x.startswith('runs_') else os.path.join(KT, x) for x in a]
    for attempt in range(4):   # transient out-of-memory failures on an 8 GB machine are retried
        r = subprocess.run([sys.executable, os.path.join(KT, 'src', a[0])] + a[1:], cwd=os.path.join(KT, 'src'),
                           capture_output=True, text=True, env={**os.environ, 'NT': '1', 'PYTHONIOENCODING': 'utf-8'})
        if r.returncode == 0 or 'memory' not in (r.stderr or '').lower(): break
        time.sleep(60)
    msg = (r.stdout.strip().splitlines() or [''])[-1] if r.returncode == 0 else 'ERR ' + (r.stderr.strip().splitlines() or [''])[-1]
    log.write(f'{time.strftime("%H:%M:%S")} {time.time() - t:.0f}s rc={r.returncode} {j} | {msg[:200]}\n')
with ThreadPoolExecutor(N) as ex: list(ex.map(run, jobs))
log.write('ALL DONE\n')
