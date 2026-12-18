"""Evaluate the frozen runs and analyze a matched one-step perturbation."""
import time
from pathlib import Path
import subprocess
import sys

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    while not all((root/'runs'/f'{s}-{p}'/'weights-60.pt').exists()
                  for s in (307,919) for p in ('random','hard','guided')):
        time.sleep(20)
    time.sleep(1)
    for script in ('analyze.py','mechanism.py','report.py'):
        subprocess.run([sys.executable,str(root/script)],cwd=root,check=True)
