"""Sequential runner for the 3 v2 HighResMoEUNet + Thin-Loss Sampling experiments on MPS."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
ARMS = ['v2-moe-uniform', 'v2-moe-thinsamp4x', 'v2-moe-w6-thinsamp4x']

t_all = time.perf_counter()
for arm in ARMS:
    t0 = time.perf_counter()
    print(f'\n==================== RUNNING {arm} (seed=1201, 60 epochs) ====================', flush=True)
    subprocess.run([PY, str(ROOT / 'train_moe_v2.py'), '--seed', '1201', '--arm', arm, '--epochs', '60'], check=True)
    print(f'Finished {arm} in {(time.perf_counter() - t0) / 60:.1f} min', flush=True)

print(f'\nAll 3 v2 arms finished in {(time.perf_counter() - t_all) / 60:.1f} min. Running analysis...', flush=True)
subprocess.run([PY, str(ROOT / 'analyze_moe_v2.py')], check=True)
