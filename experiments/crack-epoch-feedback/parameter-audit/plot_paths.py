"""Plot measured movement from common warm weights and aligned validation records."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
                     'axes.unicode_minus':False,'savefig.facecolor':'white'})
fig,(left,right)=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
for seed,color in [(1015,'#ac7253'),(1021,'#8299b7'),(1009,'#086653')]:
    a=np.load(DATA/f'trajectory-{seed}.npz')
    v=a['geometry'].sum(1)
    cos=v[:,2]/np.maximum(1e-20,np.sqrt(v[:,0]*v[:,1]))
    left.plot(a['steps'],cos,'.-',lw=1.8,color=color,label=f'시드 {seed}')
left.set_xscale('log')
left.set_xticks([1,8,64,214,1000,2354],['1','8','64','214','1,000','2,354'])
left.set(xlabel='공통 출발 이후 업데이트 횟수 (로그 눈금)',ylabel='누적 가중치 변화 방향의 코사인',ylim=(0,1.045),
         title='같은 출발점에서 두 모델이 움직인 방향')
left.legend(frameon=False,fontsize=8)
rows=json.loads((DATA/'validation-path.json').read_text())
for key,label,color in [('random','무작위','#67736c'),('selected','고손실 특징 선택','#086653')]:
    right.plot([r['step'] for r in rows],[r[key] for r in rows],'.-',lw=2,label=label,color=color)
right.set(xlabel='공통 출발 이후 업데이트 횟수',ylabel='검증 미세균열 재현율',
          title='같은 업데이트 횟수에서의 성능 · 21쌍 평균',ylim=(.50,.87))
right.yaxis.set_major_formatter(PercentFormatter(1,0))
right.legend(frameon=False,fontsize=8)
for ax in [left,right]:
    ax.grid(axis='y',color='#dfe6e1',lw=.7)
fig.savefig(ROOT/'학습경로.png',dpi=170)
