"""Bundle reproducible inputs (code and local results only)."""
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'crack-sampling'
paths=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in {'.py','.md','.json','.npz','.csv','.png'}]
paths += [PREV/n for n in ['prepare.py','experiment.py','evaluate.py','reproduce.md','data.json']]
with zipfile.ZipFile(ROOT/'matched-replay-study.zip','w',zipfile.ZIP_DEFLATED) as out:
    for path in sorted(paths):out.write(path,path.relative_to(ROOT.parent))
with zipfile.ZipFile(ROOT/'matched-replay-study.zip') as out:
    assert out.testzip() is None and len(out.namelist())==len(paths)
