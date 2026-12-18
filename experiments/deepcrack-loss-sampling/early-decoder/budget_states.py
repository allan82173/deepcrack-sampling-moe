"""Keep the rolling optimizer snapshots near the expected equal-time endpoint."""
import os,time
from pathlib import Path
import torch
root=Path(__file__).resolve().parent
for seed in (307,919):
    folder=root/str(seed)
    for e in range(53,61):
        while not (folder/f'epoch-{e:02}.json').exists():time.sleep(3)
        if not (folder/'resume.pt').exists():continue
        dest=folder/f'budget-state-{e:02}.pt'
        if dest.exists():continue
        tmp=folder/'read-snapshot.pt'
        os.link(folder/'resume.pt',tmp)
        state=torch.load(tmp,map_location='cpu',weights_only=False)
        if state['epoch']==e:os.replace(tmp,dest)
        else:tmp.unlink()
        # Logs appear just before the resume file is replaced; retry once.
        if not dest.exists() and state['epoch']<e:
            time.sleep(2)
            os.link(folder/'resume.pt',tmp)
            if torch.load(tmp,map_location='cpu',weights_only=False)['epoch']==e:os.replace(tmp,dest)
            else:tmp.unlink()
