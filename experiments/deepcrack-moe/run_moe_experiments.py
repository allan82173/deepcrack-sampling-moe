"""Sequential runner for the 3 MoE + Data Sampling experiments on MPS (zero GPU contention)."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
ARMS = ['moe-uniform', 'moe-hard4x', 'moe-spec-hard4x']

t_all = time.perf_counter()
for arm in ARMS:
    t0 = time.perf_counter()
    print(f'\n==================== RUNNING {arm} (seed=1201, 60 epochs) ====================', flush=True)
    subprocess.run([PY, str(ROOT / 'train_moe.py'), '--seed', '1201', '--arm', arm, '--epochs', '60'], check=True)
    print(f'Finished {arm} in {(time.perf_counter() - t0) / 60:.1f} min', flush=True)

print(f'\nAll 3 arms finished in {(time.perf_counter() - t_all) / 60:.1f} min. Running analysis...', flush=True)
subprocess.run([PY, str(ROOT / 'analyze_moe.py')], check=True)
