import json
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
def load(name):return json.loads((out/name).read_text())
r=load('endpoint.json');tr=load('trajectory.json');rep=load('replay.json');fam=load('family-sensitivity.json');px=load('pixel-change-summary.json')['all'];cov=load('coverage.json')
def fmt(x):return f'{x:+.2f}'
def row(c):return '<tr>'+''.join(f'<td>{s}</td>' for s in c)+'</tr>'
def table(headers,rows):return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in headers)+'</tr></thead><tbody>'+''.join(row(c) for c in rows)+'</tbody></table></div>'
performance=[]
for desc,key,measure in [('개입 직후 · 5에포크','epoch5','all'),('개입 직후 · 시험 실측 오탐률 일치','epoch5','exact_test'),('최종 · 60에포크','epoch60','all'),('최종 · 시험 실측 오탐률 일치','epoch60','exact_test'),('대조군과 동일 시간 예산','budget','all'),('동일 시간 · 시험 실측 오탐률 일치','budget','exact_test'),('최종 · 저대비 59장','epoch60','low')]:
    d=r['tests'][key][measure];p=np.array(d['percent']);ci=d.get('refit_ci',np.asarray(d['ci_pp'])[:,0]);diff=p[:,1,0]-p[:,0,0]
    performance.append([desc,*[f'{s:.2f}' for s in p.mean(0)[:,0]],fmt(diff.mean()),f'[{fmt(ci[0])}, {fmt(ci[1])}]',f'{fmt(diff[0])} / {fmt(diff[1])}'])
timing=[]
for seed,d in r['time'].items():
    t=np.asarray(d['seconds'])+tr[seed]['warm']['seconds']
    timing.append([seed,*[f'{v/60:.2f}분' for v in t],f'{d["score"]:.1f}초',fmt((t[1]/t[0]-1)*100)+'%',d['budget_epoch']])
epochrows=[]
for ep in (2,5,6,15,30,45,60):
    numbers=[t['epochs'][ep-2] for t in tr.values()]
    va=np.array([v[ep-2] for v in r['valcurves'].values()])*100;dv=va[:,1,0]-va[:,0,0]
    epochrows.append([ep,*[f'{x["displacement_cos"]:.3f}' for x in numbers],*[f'{x["gap"]:.2f}' for x in numbers],f'{fmt(dv[0])} / {fmt(dv[1])}'])
batches=[]
for key,desc in [('changed','2~5 · 입력이 다른 배치'),('unchanged_early','2~5 · 입력이 같은 배치'),('same_after','6~60 · 입력이 같은 배치')]:
    seq=[x['windows'][key] for x in tr.values()]
    batches.append([desc,sum(x['n'] for x in seq),*[f'{x["cos"]:.3f}' for x in seq]])
replays=[]
for identifier,subset in [('307',[x for x in rep if x['seed']==307]),('919',[x for x in rep if x['seed']==919]),('합계',rep)]:
    y=np.array([x['loss_gain'] for x in subset]);fixed=np.array([x['fixed_bn_gain'] for x in subset]);avg=y[:,:2].mean(1)
    replays.append([identifier,len(y),f'{(avg>0).sum()} / {len(y)}',f'{(y[:,2]>0).sum()} / {len(y)}',f'{y[:,2].mean():+.6f}',f'{fixed.mean():+.6f}'])
print('Replay',replays);print('Trajectory',epochrows);print('Batches',batches);print('Time',timing)
headtransfer=r['tests']['head_on_control']['all']['mean_delta_pp'][0];p=px['thin'] if 'thin' in px else next(iter(px.values()))
summary=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>초반 디코더 기울기 샘플링 검증</title><style>*{{box-sizing:border-box}}body{{margin:0;color:#20372f;background:#f5f7f4;font:16px/1.65 system-ui;word-break:keep-all}}main{{max-width:990px;background:white;margin:auto;padding:32px clamp(16px,5vw,54px)}}h1{{line-height:1.2}}h2{{font-size:22px;margin:32px 0 9px;color:#185742}}td,th{{border-bottom:1px solid #d7dfdb;text-align:left;padding:7px}}table{{border-collapse:collapse;width:100%;font-size:14px}}.scroll{{overflow:auto}}a{{color:#165f52}}small{{color:#50645a}}p{{margin:9px 0}}</style><main><small>DeepCrack · U-Net · Apple M4 Pro · 두 시드</small><h1>초반의 더 좋은 타일 선택이 끝까지 남았나?</h1><p><b>초반 디코더 기울기를 계산한 정책의 최종 우위는 입증되지 않았다.</b> 검증에서 정한 동일 오탐 기준에서 60에포크 재현율은 고손실 무작위 68.86%, 초반 디코더 68.71%였다. 대조군과 같은 학습 시간에서는 68.86%와 68.94%였다. 두 비교 모두 사진 재표집 구간이 0을 포함한다.</p>
<h2>무엇만 바꿨나?</h2><p>첫 에포크는 공통이다. 2~5에포크에는 실제 현재 모델의 마지막 디코더 블록과 출력층 기울기로 고난도 후보를 비교했다. 같은 배치의 이웃과 증강을 유지하고 두 학습 참조 패널에서 예상되는 이득 중 작은 값이 가장 큰 후보를 택했다. 기존 무작위 후보와 대안 최대 두 개를 비교한다. 후보 평가 중 변한 BN 통계는 복원했다. 6~60은 같은 시드 두 모델의 배치 구성·순서·증강·학습률을 일치시켰다. 공통 후보 순위와 교체 자리는 기존 기준 실행에서 가져왔다.</p>
<p>초반 560개 우선 자리 중 대안이 있었던 자리는 333개, 실제 다른 선택은 206자리(184배치)였다. 초반 17,280개 타일 노출 중 1.19%다. 워밍업 이후 {cov['totals']['seen_batches']:,}개 배치 쌍을 전수 대조했고 전환 후 14,850개 모두 입력 ID와 순서가 같았다.</p>
<h2>성능과 추가 계산 비용</h2>{table(['측정 시점','고손실 무작위 %','초반 디코더 %','차이 %p','95% 구간','시드별 차이'],performance)}
<p>주 평가는 독립된 검증 사진에서 임계값을 정한 뒤 시험 237장에 적용한다. 시험 실측 오탐률 일치는 시험에서 대조군의 배경 오탐률과 같도록 인접 임계값을 보간한 ROC 비교다. 이 비교의 신뢰구간은 매 재표집에서 임계값을 다시 구한다. 두 시드 고정이며, 이미 과거 실험에서 본 시험 세트다. 파일명 접두어 60개 묶음 단위로 재표집해도 60에포크 차이의 구간은 [{fmt(fam['epoch60']['all']['ci_mean_pp'][0])}, {fmt(fam['epoch60']['all']['ci_mean_pp'][1])}]%p였다. 접두어는 촬영 현장의 대리 지표다.</p>
{table(['시드','무작위 시간','디코더 시간','순수 추가 점수 계산','총 시간 차이','예산 내 마지막 에포크'],timing)}
<p>비교군을 같은 기기에서 다시 학습하고 배치별 실행 순서를 교대해 동기화한 시간을 쟀다. 공통 워밍업을 포함한 학습·샘플 선택 시간이며, 파라미터 감사 저장·재생, 시험 추론, 공통 후보 목록의 선행 생성 시간은 제외한다. 같은 시간 비교에서는 대조군 60에포크 예산 안에 끝난 마지막 정수 에포크를 사용했다. 바로 다음 에포크까지 허용한 민감도 분석에서도 차이는 {fmt(r['tests']['budget_next']['all']['mean_delta_pp'][0])}%p다.</p>
<h2>가중치는 얼마나 다르게 학습됐나?</h2>
<p>각 배치에서 실제 옵티마이저 스텝 전후의 1,942,577개 계수 차이를 구해 14개 블록별 두 업데이트의 길이·내적·거리를 기록했다. 7,989개 좌표는 매 배치의 변화량을 개별 보관했다(마지막 디코더와 출력층 전체 포함). 모든 에포크 종료의 전체 가중치와 BN 상태를 별도로 보관했다. 아래 코사인은 1이면 같은 방향이다.</p>
{table(['배치 구분','쌍의 수','업데이트 방향 중앙값 307','919'],batches)}
{table(['에포크','공통 워밍업 대비 총 이동 코사인 307','919','모델 간 L2 거리 307','919','검증 재현율 차이 %p'],epochrows)}
<p>두 시드의 공통 워밍업을 다시 수행해 체크포인트의 모든 좌표·BN 상태가 정확히 일치함을 확인했다. 2~60에포크 동안 저장한 개별 좌표의 배치 변화량을 더해 다음 체크포인트와 대조한 최대 절대오차는 3×10⁻¹⁰ 미만이었다. 입력이 같아진 뒤에도 다른 업데이트가 발생한다. 이미 가중치·모멘트·BN 상태가 달라졌기 때문이다. 두 모델 좌표가 멀어졌다는 사실은 어느 모델이 픽셀을 더 정확히 분류하는지 알려주지 않는다. 실제로 최종 대조군의 앞부분에 실험군 출력층 17개 계수만 이식했을 때, 검증 오탐률을 맞춘 재현율 변화는 {fmt(headtransfer)}%p였다.</p>
<h2>타일 선택 자체의 효과는 다른 사진으로 옮겨 갔나?</h2><p>실제로 선택이 달랐던 184개 배치 모두에서 개입군의 해당 스텝 직전 가중치·Adam 상태로 되돌아가 고손실 무작위 타일을 넣은 업데이트와 실제 선택 업데이트를 각각 수행했다. 실제 선택이 참조 패널과 전체 검증 30장에서 가는 균열/주변 배경의 균형 BCE를 더 낮췄는지 측정했다. 양수는 실험군 이득이다. 참조 패널은 후보 선정에도 쓰였고 검증 사진은 점수에 쓰이지 않았다.</p>
{table(['시드','재생 배치','학습 참조 두 패널 평균 개선','검증 개선','평균 검증 이득(BCE)','BN 고정 시 평균'],replays)}
<p>이는 개입군이 실제로 도달한 상태에서의 국소 대조다. 여러 스텝의 효과는 비선형적으로 누적되며, 같은 검증 사진을 재사용하므로 배치들을 독립 임상시험처럼 취급하거나 한 스텝 이득을 합산해 최종 재현율을 분해할 수 없다.</p>
<p>최종 시험의 실제 가는 균열 픽셀 중 실험군만 찾은 비율은 {p['early_only_pct']:.2f}%, 대조군만 찾은 비율은 {p['hard_only_pct']:.2f}%다. 서로 다른 파라미터와 예측 마스크가 근소한 순차이로 이어진 경로를 보여준다. 개별 심층 계수에 인과적 성능 기여율을 배정할 근거는 없다.</p>
<figure style="margin:16px 0"><img src="pixel-examples.png" style="max-width:100%" alt="두 대표 사진의 원본, 가는 균열 정답, 두 시드 합산 검출 변화"><figcaption>사진별 순증가와 순감소 픽셀 수가 각각 가장 큰 두 사진에서 차이가 두드러진 128×128 영역이다. 가운데 노랑은 가는 균열 정답, 오른쪽 청록은 실험군이 더 자주 찾은 정답, 분홍은 대조군이 더 자주 찾은 정답이다. 평균 효과는 위의 237장 전수 집계를 기준으로 한다.</figcaption></figure><details><summary>검산용 자료</summary><p><a href="design.md">고정한 실험 설계</a> · <a href="coverage.json">배치 전수 점검</a> · <a href="endpoint.json">같은 시간·오탐률 평가와 검증곡선</a> · <a href="trajectory.json">에포크·블록별 가중치 분석</a> · <a href="replay.json">184개 반사실 재생</a> · <a href="pixel-change-photos.json">시험 사진별 픽셀 변화</a> · <a href="family-sensitivity.json">파일명 묶음 민감도</a> · <a href="307/trace-02.npz">배치·좌표 추적 파일 예시</a></p></details></main></html>'''
(out/'실험결과.html').write_text(summary)
