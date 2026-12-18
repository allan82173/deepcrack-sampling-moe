"""Render the locked results; percentage points are differences in recall."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent


def render():
    s=json.loads((ROOT/'results.json').read_text());o=json.loads((ROOT/'one-step.json').read_text())
    main=s['results']['main']; means=np.array(main['mean'])*100
    per=np.array(main['per_seed'])*100; cis=np.array(main['interval'])*100
    names=['무작위','고손실 특징만','손실 예측 + 교체 가치']
    def pair(a,b,idx):
        diff=means[b,0]-means[a,0]; by=per[:,b,0]-per[:,a,0]
        return f'{diff:+.2f}%p [{cis[0,idx,0]:+.2f}, {cis[1,idx,0]:+.2f}], 시드별 {by[0]:+.2f} / {by[1]:+.2f}%p'
    matched=s['results']['matched_val_fpr']
    matched_means=np.array(matched['mean'])*100
    matched_intervals=np.array(matched['interval'])*100
    fixed_gain=matched_means[2,0]-matched_means[0,0]
    fixed_increment=matched_means[2,0]-matched_means[1,0]
    table=''.join(f'<tr><th>{name}</th><td>{x[0]:.2f}%</td><td>{x[1]:.2f}%</td><td>{x[2]:.2f}%</td></tr>' for name,x in zip(names,means))
    ref=np.concatenate([np.array([[row['n'],row['hit_candidate'],row['hit_uniform'],row['exposure']] for row in x['swaps']]) for x in s['seed'].values()])
    swaps=[item for run in s['seed'].values() for item in run['swaps']]
    score_hits=[item['hit_added'] for item in swaps if item['n']]
    count=sum(item['n'] for item in swaps)
    differing=sum(item['changed_slots'] for item in swaps)/max(1,count)
    distinct=sum(item['distinct_added_ids'] for item in swaps)/max(1,count)
    probes=[];cs=[];weightsonly=[];decomposed=[];hard_scores=[]
    for v in o.values():
        if not v:continue
        p=np.asarray([r['probes'] for r in v]);p=p[...,0]
        # Output probabilities are evaluated on the same held-out panel for all states.
        total=p[:,2,2]-p[:,0,0]
        w=(p[:,2,0]-p[:,0,0]+p[:,2,2]-p[:,0,2])/2
        probes.append(total.mean());weightsonly.append(w.mean());decomposed.append((total-w).mean())
        hard_scores.append((p[:,2,2]-p[:,1,1]).mean())
        cs.append(np.median([r['update_cos'][1] for r in v]))
    sec=np.array([[x[p]['compute'] for p in ('random','hard','guided')] for x in s['seed'].values()])
    sensitivity=''
    for k,title in [('matched_val_fpr','동일한 검증 오탐률에 맞춘 경우'),('different_filename_prefix','학습과 파일명 접두어가 겹치지 않는 시험 사진')]:
        other=s['results'][k]; mm=np.array(other['mean'])*100
        sensitivity+=f'<li>{title}({other["n"]}장)에서 무작위 대비 재현율 차이는 고손실 특징만 {mm[1,0]-mm[0,0]:+.2f}%p, 새 방식 {mm[2,0]-mm[0,0]:+.2f}%p였다.</li>'
    tr=np.mean(np.asarray(s['thin_transitions']),0)*100
    motion=''
    for seed,track in s['movement'].items():
        motion+=f'<tr><th>{seed}</th>'+''.join(f'<td>{track[str(e)][1]:.3f}</td>' for e in (5,15,30,60))+'</tr>'
    tested=sum(map(len,o.values()))
    (ROOT/'실험결과.html').write_text(f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>DeepCrack 60에포크 샘플링 비교</title><style>
body{{background:#f6f8f3;color:#162d23;font:16px/1.72 "Apple SD Gothic Neo",sans-serif;word-break:keep-all;margin:0}}main{{max-width:820px;padding:32px clamp(20px,6vw,64px);margin:auto}}h1{{font-size:clamp(26px,4vw,40px);line-height:1.25}}h2{{font-size:21px;border-top:1px solid #becfc1;padding-top:18px}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid #c3d0c7;padding:7px;text-align:right}}th:first-child{{text-align:left}}a{{color:#086653}}small{{color:#526459}}li{{margin:6px 0}}
</style><main><small>DeepCrack · 폭 16 U-Net · Apple M4 Pro · 60에포크</small><h1>틀릴 만한 패치를 한 번 더 볼 가치가 있었을까?</h1>
<p>공식 시험 사진 237장에서 실제 미세균열 픽셀 중 모델이 찾은 비율을 비교했다. 새 방식의 무작위 대비 평균 차이는 <b>{means[2,0]-means[0,0]:+.2f}%p</b>였다. 고손실 특징만 사용한 대조군 대비 차이는 <b>{means[2,0]-means[1,0]:+.2f}%p</b>였다. 방법별로 검증 F1이 가장 높은 판정 기준을 사용한 결과다.</p>
<p>현장에서 오경보를 늘릴 수 없다면 결론이 달라진다. 세 모델의 판정 기준을 검증 사진에서 같은 배경 오탐률에 맞추자, 시험 사진에서 새 방식의 이득은 무작위 대비 <b>{fixed_gain:+.2f}%p</b> (95% 구간 {matched_intervals[0,1,0]:+.2f}~{matched_intervals[1,1,0]:+.2f}), 고손실 예측만 쓴 경우 대비 <b>{fixed_increment:+.2f}%p</b> ({matched_intervals[0,2,0]:+.2f}~{matched_intervals[1,2,0]:+.2f})였다. 어려운 타일을 예측하는 데에는 이전 손실이 유용했다. 교체 가치 계산이 같은 오탐 조건에서 추가 검출력을 준다는 증거는 얻지 못했다.</p>
<h2>같은 학습 예산에서 세 가지 선택</h2><p>균등군은 한 주기마다 2,160패치를 한 번씩 본다. 고손실 대조군은 새 방식과 같은 자리를 비우고, 면적이 비슷하며 고손실 예측 점수대까지 같은 후보에서 무작위로 대체 타일을 고른다. 두 교체 조건은 반복 횟수·고유 타일 수·예측 점수대·증강이 같다. 균등군과의 차이에는 일부 타일을 두 번 보면서 다른 타일을 건너뛴 효과도 포함된다. 새 방식은 균열 면적·가는 균열 비율·균열과 주변의 명암 차이·질감·경계 비율을 사용한다. 따라서 이미 정답 마스크가 있는 학습 타일을 대상으로 한다. 이전 주기에 어떤 패치에서 손실이 높았는지 학습해 다른 원본의 어려운 후보를 찾는다. 원래 들어갈 패치와 균열 면적이 ±5% 이내이고, 두 학습 사진 묶음 모두에서 후보의 업데이트가 더 유리할 것으로 계산될 때만 교체한다. 다른 원본에서 배운 오류가 옮겨가는지, 반복으로 균열 픽셀 노출이 줄지는 않는지도 측정했다.</p>
<table><thead><tr><th>60에포크 종료 모델</th><th>미세균열 재현율</th><th>전체 균열 IoU</th><th>배경 오탐률</th></tr></thead><tbody>{table}</tbody></table>
<ul><li>고손실 특징만 – 무작위: {pair(0,1,0)}.</li><li>새 방식 – 무작위: {pair(0,2,1)}.</li><li>교체 가치 추가 – 고손실 특징만: {pair(1,2,2)}.</li></ul>
<small>구간은 두 시드를 고정하고 동일 시험 사진을 짝지어 재표집한 95% 구간이다. 시드 307과 919의 결과를 순서대로 표시했다. 전체 IoU는 실제와 예측 균열의 교집합/합집합이다.</small>
<h2>고손실 예측과 실제 업데이트</h2><p>학습 주기당 평균 {ref[:,0].mean():.1f}개를 교체했다. 고점수 후보 중 실제로 같은 주기의 무작위 모델에서 손실 상위 25%에 든 비율은 {100*ref[:,1].mean():.1f}%(균등 기대 {100*ref[:,2].mean():.1f}%)였다. 실제 교체한 패치에서는 평균 {100*np.mean(score_hits):.1f}%였고, 전체 균열 픽셀 노출 차이는 {100*ref[:,3].mean():+.3f}%였다. 두 교체 방법은 전체 교체 자리의 {100*differing:.1f}%에서 서로 다른 패치를 선택했다. 에포크별로 반복된 패치 집합 자체가 달랐던 비율은 {100*distinct:.1f}%였다.</p>
<p>공통 워밍업 직후 두 방법의 선택이 실제로 달랐던 자리 중 {tested}개를 뽑아 따로 재생했다. 같은 16장 중 15장, 출발 가중치와 Adam 상태를 유지했다. 새 타일과 원래 타일로 얻은 전체 가중치 업데이트 방향의 코사인은 시드별 중앙값 평균 {np.mean(cs):.3f}였다(1은 같은 방향). 다른 검증 사진에서 실제 가는 균열과 배경의 평균 예측확률 격차 차이는 원래 타일 대비 {100*np.mean(probes):+.3f}%p, 실제 고손실 대조군이 고른 타일 대비 {100*np.mean(hard_scores):+.3f}%p였다. 가중치와 배치 정규화 통계값을 서로 바꾼 진단에서 원래 타일 대비 효과는 가중치 {100*np.mean(weightsonly):+.3f}%p, 통계 {100*np.mean(decomposed):+.3f}%p였다. 두 교체 순서를 평균했다. 이는 증강하지 않은 한 스텝의 진단이며 최종 재현율의 인과 분해는 아니다.</p>
<p>훈련 전반에서 무작위와 새 방식이 공통 워밍업에서 얼마나 다른 방향으로 갔는지 실제 가중치로 대조했다.</p><table><tr><th>시드</th><th>5에포크</th><th>15</th><th>30</th><th>60</th></tr>{motion}</table>
<p>공식 시험에서 새 방식만 발견한 미세균열 픽셀은 전체 정답의 {tr[1,1]:.2f}%, 무작위만 발견한 픽셀은 {tr[1,2]:.2f}%였다.</p>
<h2>비교가 성립하는 범위</h2><ul>{sensitivity}<li>세 방식의 에포크·업데이트 수는 같다. 공통 첫 에포크와 검증·저장을 제외한 시드당 학습·선택 시간은 무작위 {sec.mean(0)[0]/60:.1f}분, 고손실 특징만 {sec.mean(0)[1]/60:.1f}분, 새 방식 {sec.mean(0)[2]/60:.1f}분이다. 고손실 대조군은 이미 계산된 후보 목록을 읽었으므로 이 시간은 단독 실행 비용을 나타내지 않는다.</li><li>공식 학습 300장을 270/30장으로 나눴고, 시험 237장은 방법을 고정한 뒤 평가했다. 검증 F1로 임계값을 골랐다. 폭 3px 이하는 원본 정답 중심선에서 경계 거리로 구한 근사치다.</li><li>폭 16 U-Net의 파라미터는 1,942,577개다. 고손실 대조군은 새 방식이 산출한 후보 목록을 공유하는 통제 실험이다. 이 비교는 SegFormer 연구에서 얻은 가설을 새로운 데이터·모델에서 검증한다.</li></ul>
<p><a href="protocol.md">실험 설계</a> · <a href="results.json">시드별 원시 결과</a> · <a href="one-step.json">가중치 교체 진단</a> · <a href="test-by-photo.npz">사진별 픽셀 집계</a> · <a href="https://github.com/yhlleo/DeepCrack">DeepCrack 공식 배포처</a></p></main></html>''')


if __name__=='__main__':render()
