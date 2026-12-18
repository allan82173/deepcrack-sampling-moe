import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
base=Path(__file__).resolve().parent
d=json.loads((base/'summary.json').read_text())['difference'];r=json.loads((base/'reserve-summary.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(8.4,2.6),sharey=True,layout='constrained')
for ax,lab,seeds,a,b in [(axs[0],'Primary · 81 images',[17,29,43],d['full-threshold']['seeds'],d['full-extra_source']['seeds']),(axs[1],'Reserved · 22 images',[61,79,97],np.subtract(r['full-diagnostic']['seed_recall'],r['threshold-diagnostic']['seed_recall']),np.subtract(r['full-diagnostic']['seed_recall'],r['extra_source-diagnostic']['seed_recall']))]:
    x=np.arange(3);ax.bar(x-.18,a,.36,color='#006858',label='vs. threshold only');ax.bar(x+.18,b,.36,color='#d7833d',label='vs. extra source training')
    ax.axhline(0,color='#444',linewidth=.8);ax.axhline(2,color='#888',linestyle=':',linewidth=.8)
    ax.set_xticks(x,[f'Seed {i}' for i in seeds]);ax.set_title(lab);ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Recall difference (pp)');axs[1].legend(fontsize=7,loc='upper left')
fig.savefig(base/'seed-effects.png',dpi=190)
