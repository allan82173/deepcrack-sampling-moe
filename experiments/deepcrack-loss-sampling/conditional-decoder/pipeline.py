from pathlib import Path
import sys,time,subprocess
root=Path(__file__).resolve().parent
while not (root/'runs/4051-hard/select-60.npz').exists():time.sleep(15)
for script in ('prospective.py','endpoint.py','bn_preview.py'):
    subprocess.run([sys.executable,'-u',str(root/script)],cwd=root,check=True)
