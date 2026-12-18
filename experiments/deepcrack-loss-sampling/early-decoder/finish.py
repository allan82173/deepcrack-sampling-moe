from pathlib import Path
import subprocess,sys,time
root=Path(__file__).resolve().parent
while not (root/'919'/'epoch-60.json').exists():time.sleep(20)
for script in ('endpoint.py','replay.py','trajectory.py'):
    subprocess.run([sys.executable,'-u',str(root/script)],check=True)
