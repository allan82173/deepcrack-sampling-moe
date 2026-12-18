from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from report import ROOT,read
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,(left,right)=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
src=read('prediction-summary.json');rgb=read('rgb-prediction-summary.json')
for k,(r,name,j,color) in enumerate([(src,'면적 단독',1,'#7f8790'),(src,'학습한 특징 점수',0,'#136e70'),(rgb,'RGB 점수 (보조)',0,'#5264a8')]):
    score=r['means_auc_precision']['area' if j else 'learned'][0]
    lo,hi=r['auc_ci95'][j]
    left.hlines(k,lo,hi,color=color,lw=2);left.scatter(score,k,color=color,s=45)
left.set(yticks=[0,1,2],yticklabels=['면적 단독','학습한 특징 점수','RGB 점수 (보조)'],ylim=(2.5,-.5),xlim=(.45,1),xlabel='AUROC (점과 95% 구간)',title='처음 보는 사진의 고손실 예측')
left.axvline(.5,lw=1,color='#999999',ls='--')
res=read('summary.json')['holdout']
for k,(typ,ref) in enumerate([('contrasts','random'),('contrasts','match'),('rgb_contrasts','random'),('rgb_contrasts','match')]):
    v=res[typ][ref];lo,hi=v['thin_ci975'];color='#136e70' if typ=='contrasts' else '#5264a8'
    right.hlines(k,lo,hi,color=color,lw=2);right.scatter(v['delta_pp'][0],k,color=color,s=45)
right.set(yticks=range(4),yticklabels=['특징 점수 - 무작위','특징 점수 - 기존 매칭','RGB 점수 - 무작위','RGB 점수 - 기존 매칭'],ylim=(3.6,-.6),xlabel='가는 균열 재현율 차이 (%p, 97.5% 구간)',title='그 점수를 써서 학습한 효과')
right.axvline(0,lw=1,color='#999999',ls='--')
for ax in (left,right):
    ax.spines[['right','top','left']].set_visible(False);ax.grid(axis='x',alpha=.18)
fig.savefig(ROOT/'two-tests.png',dpi=160,bbox_inches='tight')
