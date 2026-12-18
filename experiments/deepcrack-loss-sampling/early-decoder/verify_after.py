import sys,time,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
while not (root/'trajectory.json').exists():time.sleep(15)
for args in [('coverage.py','--strict'),('cluster_check.py',),('pixel_changes.py',)]:
    subprocess.run([sys.executable,'-u',*args],cwd=root,check=True)
