from pathlib import Path
import sys,subprocess,time
out=Path(__file__).resolve().parent
while not (out.parent/'runs/919-diverse/weights-60.pt').is_file():time.sleep(10)
for name in ['evaluate.py','gradient.py']:
    subprocess.run([sys.executable,'-u',str(out/name)],check=True)
