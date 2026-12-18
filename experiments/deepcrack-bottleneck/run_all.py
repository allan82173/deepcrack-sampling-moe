"""Run every job with three workers; safe to restart (finished runs are skipped, partial runs resume)."""
import subprocess, sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent; PY = sys.executable
SEEDS = (1201, 3407, 5701)
ARMS = ('uniform', 'hard4x', 'hard16x', 'hard4x-u7', 'static4x', 'rho4x', 'thinw', 'aug', 'wide')
jobs = [('fold', 777, 0), ('fold', 777, 1), ('irreducible',)] + [('run', s, a) for s in SEEDS for a in ARMS]
lock = threading.Lock(); taken = set()
def done(j):
    if j[0] == 'fold': return (ROOT / 'runs' / f'{j[1]}-uniform-fold{j[2]}' / 'done.json').exists()
    if j[0] == 'irreducible': return (ROOT / 'irreducible.npy').exists()
    return (ROOT / 'runs' / f'{j[1]}-{j[2]}' / 'done.json').exists()
def ready(j):
    if j[0] == 'irreducible': return done(jobs[0]) and done(jobs[1])
    if j[0] == 'run' and j[2] == 'rho4x': return done(jobs[2])
    return True
def command(j):
    if j[0] == 'fold': return [PY, 'train.py', '--seed', str(j[1]), '--arm', 'uniform', '--fold', str(j[2])]
    if j[0] == 'irreducible': return [PY, 'irreducible.py']
    return [PY, 'train.py', '--seed', str(j[1]), '--arm', j[2]]
def worker():
    while True:
        with lock:
            left = [j for j in jobs if j not in taken and not done(j)]
            pick = next((j for j in left if ready(j)), None)
            if pick: taken.add(pick)
        if not left: return
        if not pick: time.sleep(20); continue
        for attempt in range(3):
            print(time.strftime('%H:%M:%S'), 'start', pick, flush=True)
            with open(ROOT / 'train.log', 'a') as log: code = subprocess.call(command(pick), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            print(time.strftime('%H:%M:%S'), 'exit', code, pick, flush=True)
            if code == 0: break
if __name__ == '__main__':
    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads: t.start(); time.sleep(2)
    for t in threads: t.join()
    (ROOT / 'queue.complete').write_text(time.strftime('%Y-%m-%d %H:%M:%S'))
    print('queue complete', flush=True)
