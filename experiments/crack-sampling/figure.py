"""Display the validation trajectory and the paired test contrasts."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

root=Path(__file__).resolve().parent
font=Path("/System/Library/Fonts/AppleSDGothicNeo.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams["axes.unicode_minus"]=False
scores=[json.loads((root/f"scores-{s}.json").read_text())["checkpoints"] for s in (17,29,43)]
summary=json.loads((root/"summary.json").read_text())
fig,(left,right)=plt.subplots(1,2,figsize=(11.0,4.4),layout="constrained")
for arm,label,color in zip("RLNP",["무작위","고손실 타일 반복","특징이 비슷한 다른 타일","무작위 다른 타일"],["#4f5963","#bd4a26","#137564","#9765ab"]):
    curve=np.array([[s[k]["val"]["thin_recall"] for k in ["warm"]+[f"{arm}-{i}" for i in (1,2,3)]] for s in scores])
    left.plot([3,6,9,12],curve.mean(0)*100,marker="o",ms=4,color=color,label=label)
left.set(title="학습이 진행될 때의 검증 성능",xlabel="예산 에포크 (16회 업데이트)",ylabel="가는 균열 재현율 (%)",xticks=[3,6,9,12])
left.legend(frameon=False,fontsize=9)
right.axvline(0,color="#333333",lw=1)
for j,(key,label) in enumerate([("L-R","고손실 반복 - 무작위"),("N-L","특징 매칭 - 고손실 반복"),("N-P","특징 매칭 - 임의 매칭")]):
    for k,(cap,color) in enumerate([("3","#265aa1"),("time","#d46a27")]):
        x=summary[cap]["paired"][key]
        lo,hi=x["interval_pp"]
        right.hlines(j+(k-.5)*.22,lo,hi,color=color,lw=2)
        right.scatter(x["mean_pp"],j+(k-.5)*.22,c=color,s=24,label=(["같은 업데이트 수","같은 시간 한도"][k] if j==0 else None))
right.set(title="테스트에서 두 방식 간 차이",xlabel="가는 균열 재현율 차이 (%p)",yticks=[0,1,2],yticklabels=["고손실 반복 - 무작위","특징 매칭 - 고손실 반복","특징 매칭 - 임의 매칭"],ylim=(2.6,-.6))
right.legend(frameon=False,loc="lower right",fontsize=9)
for ax in (left,right):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(alpha=.15)
fig.savefig(root/"sampling-results.png",dpi=170,bbox_inches="tight")
