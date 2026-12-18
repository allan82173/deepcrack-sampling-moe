from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent
base=root.parent
files=[p for p in root.iterdir() if p.is_file() and p.suffix in {'.py','.md','.csv','.json','.npz','.npy','.png'}]
files += [base/'crack-sampling'/f for f in ['prepare.py','experiment.py','evaluate.py','reproduce.md','data.json']]
files.append(base/'crack-replay-matched'/'analyze.py')
with zipfile.ZipFile(root/'loss-layer-study.zip','w',zipfile.ZIP_DEFLATED) as out:
    for path in sorted(files):out.write(path,path.relative_to(base))
with zipfile.ZipFile(root/'loss-layer-study.zip') as inp:assert inp.testzip() is None
