import os
import json
import csv
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(name):return json.loads((ROOT/name).read_text())
def interval(x):return f'[{x[0]:+.2f}, {x[1]:+.2f}]'
names={'random':'무작위','match':'기존 특징 매칭','learned':'학습한 특징 점수','rgb':'RGB만 쓴 점수 (보조)'}
def main():
    d=read('summary.json'); p=read('prediction-summary.json'); rgb=read('rgb-prediction-summary.json')
    diff=d['holdout']['contrasts']
    passed=all(x['thin_ci975'][0]>0 and x['delta_pp'][1]>=0 for x in diff.values())
    h=d['holdout'];tm=d['receipt']
    lines=['# 어려운 균열을 예측하면, 그 유형을 더 학습할 가치도 예측되는가?','',
    f"주 분석층은 처음 보는 원본 패치에서 고손실을 구분했다(AUROC {p['means_auc_precision']['learned'][0]:.3f}). 5시드 동일 예산 비교에서 가는 균열 재현율 차이는 무작위 대비 {diff['random']['delta_pp'][0]:+.2f}%p, 기존 특징 매칭 대비 {diff['match']['delta_pp'][0]:+.2f}%p였다. 두 대조군에 대한 우위 및 IoU 유지라는 사전 조건을 "+('충족했다.' if passed else '충족하지 못했다.'),'',
    '## 1. 고손실 예측','',
    '워밍업된 SegFormer-B0의 손실을 진단 사진에서만 관찰해 분석층을 적합했다. 모델과 분석층이 모두 처음 보는 공식 검증 패치 25장의 균열 타일 142개에서 점수 순위를 확정한 뒤 실제 손실을 열었다. 실제 고손실은 36개다. 구간은 시드와 사진을 함께 재표집한 95% 백분위다.','',
    '| 점수 | AUROC | 95% 구간 | 선택 상위 36개 중 실제 고손실 비율 |','|---|---:|---:|---:|']
    for name,r,key,i in [('다섯 특징 분석층',p,'learned',0),('면적만 사용',p,'area',1),('RGB 보조 분석층',rgb,'learned',0)]:
        v,pr=r['means_auc_precision'][key];lo,hi=r['auc_ci95'][i]
        lines.append(f'| {name} | {v:.3f} | {lo:.3f}~{hi:.3f} | {pr*100:.1f}% |')
    ft=os.environ.get('CRACK_ASSETS','/tmp/crack-sampling-assets')
    feat=np.load(Path(ft)/'val-meta.npz')['features']
    gray=np.load(Path(ft)/'loss-layer/rgb-val.npy')[:,0]
    med=[]
    for path in sorted(ROOT.glob('predict-*.npz')):
        z=np.load(path); idx=z['ids']; order=np.argsort(-z['loss'])
        columns=np.column_stack((100*feat[idx,0],feat[idx,2],255*gray[idx]))
        med.append([np.median(columns[order[k]],axis=0) for k in (slice(0,36),slice(36,None))])
    hi,lo=np.mean(med,axis=0)
    lines+=['| 무작위의 기댓값 | 0.500 | — | 25.4% |','',
        f"검증 사진에서 고손실 / 나머지 타일의 균열 면적 중앙값은 {hi[0]:.2f}% / {lo[0]:.2f}%, 균열과 주변의 밝기 차이는 {hi[1]:.1f} / {lo[1]:.1f}, 평균 휘도는 {hi[2]:.1f} / {lo[2]:.1f}였다(시드별 중앙값의 평균, 휘도 0~255).",'',
        f"다섯 특징 분석층의 면적 단독 대비 AUROC 차이는 {p['means_auc_precision']['learned'][0]-p['means_auc_precision']['area'][0]:+.3f} (95% 구간 {p['auc_ci95'][2][0]:+.3f}~{p['auc_ci95'][2][1]:+.3f})였다. 한 특징을 검증 타일 사이에서 무작위로 섞는 보조 분석에서 가장 큰 AUROC 감소는 주 분석층의 면적률(0.137), RGB 보조층의 평균 밝기(0.198)에서 나왔다. 이는 해당 데이터에서의 예측 의존도이며 균열 난이도의 물리적 원인으로 해석할 수 없다.",'',
        '## 2. 같은 학습 기회를 어디에 배정했나','',
        '주 분석은 기존 매칭과 동일한 마스크 기반 다섯 특징을 쓴다. 진단 패치별로 과도하게 가중되지 않도록 가중한 쌍별 순위 회귀에서 주효과·상호작용을 학습한다. 기존 매칭은 고손실 예마다 거리상 가장 가까운 다른 타일을 고른다. 무작위는 후보 모두에 같은 확률을 준다. 모든 모델의 출발 가중치와 옵티마이저 상태는 시드 내에서 동일하다.','',
        '각 방법은 동일한 양성 타일 512개를 보았다. 그중 384개는 1회, 128개는 3회였다. 배경 타일 768개는 각 1회였다. 매 블록의 새 사진에서 128개를 모두 기본 배치에 넣고 32개를 두 번 더 보여준다. 3에포크마다 분석층을 다시 적합했다. 진단 사진과 학습 후보 사진은 부모 패치가 겹치지 않는다. 첫 블록은 공통 워밍업이다.','',
        '| 방법 | 실제 학습 블록에서 선택한 32개 중 실제 고손실 비율 | 분기 후 학습·진단 시간 (3블록 합산 평균) |','|---|---:|---:|']
    for a in names:
        lines.append(f"| {names[a]} | {100*tm[a]['precision']:.1f}% | {3*tm[a]['seconds']:.2f}초 |")
    lines+=['','모두 M4 Pro에서 192회 업데이트, 배치 8, 분기 후 진단 타일 384회 순전파를 사용했다. 선택을 잠근 뒤 실제 후보 손실을 계측한 감사와 최종 평가는 학습 시간에서 제외했다. 통제 실험의 무작위 군에도 동일한 진단 연산을 부과했다. 운영 시 무작위 선택은 그 비용을 절약할 수 있다. CPU에서 한 번 구축한 특징 배열도 재사용했다.','',
        '## 3. 가는 균열 검출','',
        f"공식 학습에서 원본 단위로 따로 떼어 둔 {h['patches']}개 패치가 주 평가 세트다. 학습 양성 타일의 폭 하위 1/3({read('partition.json')['thin_cutoff']:.3f}픽셀 이하)을 적용하면 가는 균열은 110타일, {h['thin_patches']}개 원본 패치, {h['thin_pixels']:,}픽셀이다. 검증 배경 오탐 1%에서 정한 임계값을 평가에 그대로 적용했다. 공식 시험 93장은 같은 데이터셋의 보조 비교다.",'',
        '| 방법 | 주 평가 재현율 / 전체 IoU / 오탐률 (%) | 공식 시험 재현율 / 전체 IoU / 오탐률 (%) |','|---|---:|---:|']
    for a in names:
        fmt=lambda x:' / '.join(f'{v:.2f}' for v in x)
        lines.append(f"| {names[a]} | {fmt(h['means'][a])} | {fmt(d['official']['means'][a])} |")
    lines+=['','| 주 평가 대비 | 가는 균열 재현율 차이 (%p) | 97.5% 구간 | 각 시드 차이 (%p) |','|---|---:|---:|---|']
    for method,k in [('분석층','contrasts'),('RGB 보조층','rgb_contrasts')]:
        for a,v in h[k].items():
            seedvals=', '.join(f'{n:+.1f}' for n in v['seed_thin_pp'])
            lines.append(f"| {method} − {names[a]} | {v['delta_pp'][0]:+.2f} | {interval(v['thin_ci975'])} | {seedvals} |")
    lines+=['','구간은 시드 및 원본 패치를 조건 간 짝지어 10,000회 재표집해 계산했다. 주 분석층의 두 대비에 대한 가족오류를 고려해 각각 97.5% 양측 구간을 사용했다. RGB는 주 예측 결과를 본 뒤 분할 평가 전에 고정한 보조 분석이다. RGB 점수는 마스크 없이 계산하지만 후보 풀을 균열 양성으로 구성하는 데에는 라벨이 필요하다. 모든 비교는 S2DS 한 데이터셋의 구조물 표면에 해당한다.','',
        '방법과 선행연구는 [method.md](method.md), 실행 절차는 [reproduce.md](reproduce.md), 실제 시드별 결과는 [runs.csv](runs.csv)에 있다.']
    (ROOT/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
