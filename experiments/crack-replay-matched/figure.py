from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from analyze import ROOT,read
from report import names

font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams['axes.unicode_minus']=False
d=read('summary.json')
sel=read('selection.json')['means']
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4),layout='constrained',gridspec_kw={'width_ratios':[1,1.2]})
for i,(a,x) in enumerate(sorted(sel.items(),key=lambda kv:-kv[1]['thin_recall'])):
    v=x['thin_recall']*100
    ax.barh(i,v,color='#246580' if a=='high' else '#439982' if a=='foreground' else '#aab4bb',height=.62)
    ax.text(v+1,i,f'{v:.1f}',ha='left',va='center',fontsize=9)
labels=[names[a] for a in sorted(sel,key=lambda a:-sel[a]['thin_recall'])]
ax.set(yticks=np.arange(len(sel)),yticklabels=labels,xlim=(0,70),xlabel='가는 균열 재현율 (%)',title='탐색 · 검증 패치 87장')
ax.invert_yaxis()
bx.axvline(0,color='#464646',lw=.8)
for i,(key,label) in enumerate([('high-random-wide','고손실 vs 무작위 (432개)'),('high-random-narrow','고손실 vs 무작위 (360개)'),('interaction','다양성에 따른 고손실 효과 차이'),('secondary-foreground','균열 픽셀 손실 vs 무작위 (432개)')]):
    v=d['contrasts']['holdout'][key]
    low,high=v['ci95'][0]
    bx.hlines(i,low,high,color='#246580',lw=2)
    bx.scatter(v['delta_pp'][0],i,s=33,color='#246580')
    bx.scatter(v['seed_thin_pp'],np.full(5,i+.17),s=10,color='#88969f',alpha=.8)
bx.set(yticks=range(4),yticklabels=['고손실 vs 무작위 (432개)','고손실 vs 무작위 (360개)','두 다양성 조건의 효과 차이','균열 픽셀 손실 vs 무작위 (432개)'],xlabel='가는 균열 재현율 차이 (%p)',title='확인 · 새 홀드아웃 패치 141장')
bx.invert_yaxis()
for panel in (ax,bx):
    panel.spines[['top','right','left']].set_visible(False)
    panel.grid(axis='x',alpha=.15)
    panel.set_axisbelow(True)
fig.savefig(ROOT/'effects.png',dpi=160,bbox_inches='tight')
