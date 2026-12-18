from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
fig,ax=plt.subplots(figsize=(7.2,2.35),layout='constrained')
for seed,col in [(17,'#14776b'),(29,'#ca712a'),(43,'#4a67a0')]:
    vals=json.loads((root/'checkpoints'/f'{seed}-curve.json').read_text())
    ax.plot([v['epoch'] for v in vals],[v['metric'] for v in vals],color=col,label=f'Seed {seed}',lw=1.25)
    best=max(vals,key=lambda v:v['metric'])
    ax.scatter(best['epoch'],best['metric'],s=18,color=col)
ax.axvline(8,color='#444',ls=':',lw=1)
ax.set(xlabel='Source training epoch',ylabel='Validation score (%)')
ax.spines[['right','top']].set_visible(False);ax.legend(loc='lower right',ncol=3,fontsize=8,frameon=False)
fig.savefig(root/'source-curve.png',dpi=190)
