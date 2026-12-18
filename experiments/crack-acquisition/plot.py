import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parent
with (base/'scores-29.csv').open() as f:rows=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(7.6,2.5),layout='constrained')
for ax,d in zip(axes,['Edmonton','GAPs']):
    for i in range(4):
        parts=[r for r in rows if r['domain']==d and int(r['pool'])==i]
        methods=sorted({r['policy'] for r in parts})
        scores={m:np.mean([float(r['thin_recall_at_1pct']) for r in parts if r['policy']==m]) for m in methods}
        rr=[scores[m] for m in methods if m.startswith('random')];mean=np.mean(rr)
        ax.scatter(i+np.linspace(-.17,.17,16),np.array(rr)-mean,s=12,color='#9caeb3',alpha=.8)
        ax.scatter(i,scores['joint']-mean,marker='D',s=40,color='#be572b',zorder=5)
    ax.axhline(0,lw=.8,color='#344846')
    ax.set_xticks(range(4),['1','2','3','4']);ax.set_xlabel('Candidate pool');ax.set_title('EdmCrack600' if d=='Edmonton' else 'GAPs384')
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('vs. random mean (pp)')
fig.savefig(base/'random-panels.png',dpi=170)
