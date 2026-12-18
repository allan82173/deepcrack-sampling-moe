import json
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
r=json.loads((out/'results.json').read_text());g=json.loads((out/'gradient-results.json').read_text())
expo=np.asarray([[seed,ep,*a,*b] for seed,ep,a,b in r['source_exposure']])
assert np.array_equal(expo[:,2],expo[:,6]) and np.array_equal(expo[:,5],expo[:,9]) and np.array_equal(expo[:,4],expo[:,8])
src=''
for seed in r['seed']:
    x=expo[expo[:,0]==seed]
    src+=f'<tr><td>{seed}</td><td>{x[:,2].mean():.2f}</td><td>{x[:,3].mean():.2f}</td><td>{x[:,7].mean():.2f}</td><td>{(x[:,7]-x[:,3]).mean():+.2f}</td></tr>'
perf=''
for key,title in [('matched_val_all','같은 검증 오탐 기준 · 시험 전체'),('matched_val_low','같은 검증 오탐 기준 · 저대비'),('equal_test_all','시험 전체 실측 오탐률 일치 · 전체'),('equal_within_low','저대비 집단 실측 오탐률 일치 · 저대비')]:
    d=r[key];p=np.asarray(d['percent']);b=p.mean(0);delta=p[:,1,0]-p[:,0,0];ci=d.get('refit_recall_ci_pp',np.array(d['ci_pp'])[:,0])
    perf+=f'<tr><td>{title}</td><td>{b[0,0]:.2f}</td><td>{b[1,0]:.2f}</td><td>{delta.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]</td><td>{delta[0]:+.2f} / {delta[1]:+.2f}</td></tr>'
probe='';n=sum(v['n'] for v in g.values() if isinstance(v,dict) and 'n' in v)
names=['직전 에포크 출력층','현재 배치 출력층','현재 배치 출력층 + 마지막 디코더 블록']
for name,(rho,hit,gain),f,ci in zip(names,g['pooled']['gain'],g['pooled']['fixed_bn_gain'],np.array(g['conditional_slot_bootstrap_rho']).T):
    probe+=f'<tr><td>{name}</td><td>{rho:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]</td><td>{hit*100:.1f}%</td><td>{gain:+.6f}</td><td>{f[0]:+.3f}</td></tr>'
stages=''
for seed in r['seed']:
    for e in [1,15,45]:
        d=g[f'{seed}-{e}'];stages+=f'<tr><td>{seed}</td><td>{e}</td><td>{d["n"]}</td>'+''.join(f'<td>{i[0]:+.3f}</td>' for i in d['live'])+'</tr>'
text=f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>원본 분산 60에포크와 기울기 예측력</title><style>*{{box-sizing:border-box}}body{{font:16px/1.65 system-ui;color:#22382e;background:#f3f6f4;margin:0;word-break:keep-all}}main{{max-width:930px;padding:32px clamp(15px,5vw,50px);margin:auto;background:white}}h1{{line-height:1.25}}h2{{color:#215f4b;font-size:22px;margin-top:30px}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid #d1ddd8;padding:8px;text-align:left}}.scroll{{overflow-x:auto}}a{{color:#16654c}}</style><main><small>DeepCrack · U-Net · Apple M4 Pro</small><h1>반복 학습할 타일을 여러 사진에 나누면 검출력이 달라질까?</h1>
<p><b>반복 대상으로 고른 원본은 에포크당 평균 34.80장에서 40.56장으로 늘었다. 검증에서 정한 오탐 기준을 시험에 적용하면 저대비 재현율 차이는 −0.66%p였다.</b> 저대비 시험 집단 자체에서 실제 오탐률까지 일치시키면 +1.23%p지만, 임계값을 재추정한 사진 95% 구간은 −0.91~+3.55%p다. 이번 두 시드에서 분산의 검출 이득은 확정하기 어렵다.</p>
<h2>같은 60에포크에서 실제 달라진 입력</h2><p>시드별 첫 에포크와 Adam 상태를 공유한 뒤 두 번째부터 정책을 바꿨다. 기존 고손실 무작위 대조군과 비울 자리, 후보의 난이도 점수 구간, 균열 면적 범위(±5%), 회차별 고유 타일 수와 반복 횟수, 증강과 학습률이 같다. 정수 최적화로 반복 대상이 되는 서로 다른 원본 사진 수를 최대화하고, 가능한 최적해 중 대조군에서 바뀌는 타일을 최소화했다. 대조군은 저장된 60에포크 모델을 이번 평가에서 다시 추론했다.</p>
<table><tr><th>시드</th><th>에포크당 반복 타일</th><th>무작위 원본 수</th><th>분산 원본 수</th><th>차이(장)</th></tr>{src}</table><p>2~60에포크 평균. 전체 배치에서 본 원본은 양쪽 모두 에포크당 {expo[:,4].min()}~{expo[:,4].max()}장으로 같았다. 변화는 반복 기회를 받은 원본의 수다.</p>
<h2>시험 미세균열 재현율</h2><div class="scroll"><table><tr><th>평가</th><th>고손실 무작위(%)</th><th>분산(%)</th><th>차이 %p [95% 구간]</th><th>시드 307 / 919</th></tr>{perf}</table></div>
<p>시험 전체 237장 중 가는 균열이 있는 236장을 사진의 균열과 주변 3픽셀 띠의 명암 차이로 정렬한 하위 59장이 기존 연구와 같은 저대비 집단이다. 주 평가는 검증 30장에서 시드별 균등군의 배경 오탐률에 가장 가까운 임계값을 고정했다. 보조 평가는 시험에서 대조군과 같은 실측 오탐률이 되도록 이웃한 임계값의 픽셀 집계를 보간한 ROC 비교다. 저대비 집단에도 별도로 적용했다. 95% 구간은 두 시드를 고정해 사진을 짝지어 재표집했다. 시험 실측 오탐률 일치 행은 각 재표집에서 보간 임계값까지 다시 구했다. 시험 세트는 이전 연구에서도 평가한 자료다.</p>
<h2>기울기 점수가 실제로 좋은 선택을 앞에 놓았나?</h2><p>두 시드의 공통 워밍업 직후와 분산 모델의 15·45에포크 상태에서 {n}개 교체 자리를 조사했다. 매 자리에서 같은 난이도 구간·면적 조건의 후보 3개를 무작위로 택했다. 실제 모델과 Adam 상태, 같은 배치의 다른 15타일, 증강과 학습률을 복원해 각각 한 번 업데이트했다. 검증 사진 8장에서 실제 감소한 손실(가는 균열 양성 BCE와 주변 배경 음성 BCE의 평균)과 후보별 예상 순위를 비교했다. 예측에는 겹치지 않는 두 학습 참조 패널을 쓰고, 둘 중 작은 예상 이득을 사용했다.</p>
<div class="scroll"><table><tr><th>점수</th><th>자리 내 평균 순위상관 [95%]</th><th>실제 최고 후보 적중</th><th>선택 이득 − 후보 평균(BCE)</th><th>BN 통계 고정 시 상관</th></tr>{probe}</table></div>
<p>적중의 무작위 기대값은 동률이 없으면 33.3%다. 순위상관은 각 자리의 3개 후보 안에서 계산했다. ‘현재’ 점수는 후보마다 같은 15개 이웃 타일을 두고 해당 타일 손실의 실제 기울기를 구했다. 디코더 확장은 마지막 블록과 출력층에 같은 Adam 제곱 모멘트 보정을 적용했다. 구간은 시드·시점을 고정한 자리 재표집이며 동일 모델·검증 사진 재사용의 불확실성을 모두 포괄하지 않는다.</p>
<p>기존 출력층 점수를 현재 상태로 갱신한 효과는 순위상관 +0.073(짝지은 자리 재표집 95% 구간 −0.094~+0.214)이었다. 같은 현재 상태에서 마지막 디코더 블록을 추가한 효과는 +0.286(+0.063~+0.495)이었다. 디코더 포함 방법의 최고 후보 적중률은 1에포크 후 68.8%, 15에포크 후 43.8%, 45에포크 후 34.4%였다. 한 스텝의 양호한 초기 신호는 장기 학습의 검출 성능까지 검증하지 않는다.</p><details><summary>시드·시점별 실제 순위상관</summary><table><tr><th>시드</th><th>에포크</th><th>자리</th><th>직전</th><th>현재</th><th>현재+디코더</th></tr>{stages}</table></details>
<p><a href="results.json">학습 결과와 원본 노출 수</a> · <a href="gradient-results.json">기울기 비교 원자료 집계</a> · <a href="photo-counts.npz">사진별 픽셀 집계</a> · <a href="train.py">교체 알고리즘</a> · <a href="gradient.py">기울기 진단 구현</a></p></main></html>"""
(out/'실험결과.html').write_text(text)
