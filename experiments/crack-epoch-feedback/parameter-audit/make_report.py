"""Build the human-readable diagnostic report from measured paired comparisons."""
import base64
import csv
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'


def load(name):
    return json.loads((DATA/name).read_text())


def fmt(values,scale=1,digits=3,signed=False):
    spec=('+' if signed else '')+'.'+str(digits)+'f'
    return format(values[0]*scale,spec).replace('-','−')


def bounds(values,scale=100,digits=3):
    return ' ~ '.join(format(x*scale,f'+.{digits}f').replace('-','−') for x in values[1:])


def signed(x,digits=2):
    return f'{x:+.{digits}f}'.replace('-','−')


def generate():
    d=load('summary.json'); t=d['tiles']; local=d['one_step']; fg=d['foreground_intervention']
    curve=load('validation-path.json'); hist=np.array(load('ranking-history.json'))
    geom=d['cosine_mean_of_seed_medians']; ci=d['fixed_fpr']; f=d['pixel_fraction']
    opt=load('optimizer-check.json'); coord=list(csv.DictReader((DATA/'coordinate-example.csv').open()))
    example=next(r for r in coord if r['tensor']=='segformer.encoder.patch_embeddings.1.proj.bias')
    replay=d['replay']['1009']; end=d['full_epoch_exposures']
    rows=''
    for key,title in [('encoder_1','인코더 1단계'),('encoder_2','인코더 2단계'),('encoder_3','인코더 3단계'),
                      ('encoder_4','인코더 4단계'),('decoder','특징 결합·복원부'),('classifier','마지막 픽셀 분류층')]:
        g=d['groups'][key]
        rows+=f'<tr><th>{title}</th><td>{100*g["n"]/d["n_scalar_weights"]:.2f}%</td><td>{fmt(g["cos_step"])}</td><td>{fmt(g["final_cos"])}</td><td>{fmt(g["end_sq_share"],100,3)}%</td><td>{fmt(g["end_rms"],1,5)}</td></tr>'
    # A portable HTML contains its own figure. The separate PNG is also exportable.
    fig=base64.b64encode((HERE/'학습경로.png').read_bytes()).decode()
    names=['둘 다 찾음','특징 선택만 찾음','무작위만 찾음','둘 다 놓침']
    pixels=''.join(f'<li><span>{n}</span><b>{100*v:.2f}%</b></li>' for n,v in zip(names,f))
    boost_specific=fg['specific_gap']
    rho=d['rank_correlation']['loss_advantage_to_weight_only_gap']
    local_table=''
    for key,title in [('total','관측한 전체 차이'),('weights','학습한 가중치에 배정되는 차이'),('buffers','배치 평균·분산에 배정되는 차이')]:
        v=local[key]
        local_table+=f'<tr><th>{title}</th><td>{fmt(v,100,4,True)}%p</td><td>{bounds(v,100,4)}%p</td></tr>'
    steps=replay['steps']; cosines=replay['displacement_cos']
    point=lambda i: cosines[steps.index(i)]
    repeat=load('repeat-control.json'); control=np.array([[[c[k] for k in ('gain','loss')] for c in r['comparisons']] for r in repeat]).mean(0)
    pre=f'<p class="micro">S2DS 표면 균열 · SegFormer-B0 · 21개 출발 모델 · 2026년 11월 28일</p>'
    html=f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>손실에서 실제 가중치와 검출 결과까지</title>
<style>
:root{{--ink:#182b24;--muted:#4c6558;--accent:#086653;--line:#cbd5cb}}*{{box-sizing:border-box}}
body{{margin:0;background:#f6f8f3;color:var(--ink);font:16px/1.73 Inter,"Apple SD Gothic Neo","Malgun Gothic",sans-serif;word-break:keep-all;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}}
main{{max-width:930px;margin:auto;padding:40px clamp(18px,5vw,60px) 70px}}h1,h2,h3,p,figure,ul{{margin:0}}
h1{{font-size:clamp(29px,5vw,44px);line-height:1.2;letter-spacing:-.055em;margin:12px 0}}h2{{font-size:1.36rem;line-height:1.4;letter-spacing:-.036em;margin-bottom:9px}}
p+p,table+p,figure+p,details+p{{margin-top:10px}}header{{border-top:3px solid var(--ink);padding:17px 0 20px}}section{{border-top:1px solid var(--line);padding:22px 0}}
.lead{{font-size:1.1rem}}.micro,figcaption,.small{{color:var(--muted);font-size:.85rem}}a,summary{{color:var(--accent)}}summary{{cursor:pointer;font-weight:650}}details{{margin-top:13px}}details p{{margin:8px 0}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;margin:10px 0;font-size:.91rem}}th,td{{border-bottom:1px solid var(--line);text-align:right;padding:6px 7px}}th:first-child{{text-align:left}}.wide{{min-width:520px}}.pixels{{display:grid;grid-template-columns:repeat(4,1fr);list-style:none;padding:12px 0;gap:5px}}.pixels li{{border-top:3px solid #83958b;padding:7px 0}}.pixels li:nth-child(2){{border-color:#00745a}}.pixels li:nth-child(3){{border-color:#af6540}}.pixels span,.pixels b{{display:block}}.pixels span{{font-size:.82rem}}.pixels b{{font-size:1.35rem}}figure img{{display:block;width:100%;height:auto;margin:10px 0}}code{{font-size:.9em}}footer{{font-size:.86rem;border-top:1px solid var(--line);padding-top:14px}}footer a{{display:inline-block;margin-right:12px}}
@media(max-width:540px){{main{{padding-top:18px}}.pixels{{grid-template-columns:1fr 1fr}}}}
@media print{{body{{background:white;font-size:10.5pt}}main{{max-width:none;padding:0}}h2,summary{{break-after:avoid}}figure,table{{break-inside:avoid}}}}
</style></head><body><main><header>{pre}<h1>어려운 타일을 골랐는데,<br>왜 더 많은 균열을 찾지 못했을까?</h1>
<p class="lead">타일 한 장을 교체한 직후 보였던 +0.031%p의 평균 이득은 거의 전부 <strong>배치 정규화가 새 사진들의 평균·분산을 반영한 효과</strong>로 설명됐다. 학습된 가중치만 교체했을 때는 좋아진 경우와 나빠진 경우가 상쇄됐다. 최종 모델은 <strong>새롭게 찾아낸 균열과 새롭게 놓친 균열이 거의 같은 만큼</strong> 바뀌었다.</p></header>
<section><h2>최종 평가에서 실제로 바뀐 픽셀</h2>
<p>학습에서 제외한 원본 패치 113개 중 26개에 미세균열이 있었다. 같은 정답 균열 픽셀 14,650개를 무작위 모델과 특징 선택 모델이 어떻게 판정했는지 21쌍에서 일일이 대조했다.</p>
<ul class="pixels">{pixels}</ul>
<p>무작위 재현율 56.30%, 특징 선택 56.57%. 짝지은 차이 <strong>+0.27%p</strong>의 95% 구간은 −4.93~+5.83%p였다. 사진별로 시드를 평균내면 13장에서 이득, 12장에서 손해, 1장에서 동률이었다. 두 모델 모두 검증 사진에서 배경 오탐률 약 1%에 맞춘 판정 기준을 사용했다.</p></section>
<section><h2>손실은 컸지만 균열 픽셀이 보내는 총 신호는 작았다</h2>
<p>균열이 있는 타일 자리의 12%를 다른 사진의 어려운 타일에 재배정했다. 완료된 학습 주기에서 추가로 본 타일 한 장에는 평균 <b>{end[1][0]:.0f}개</b>, 그 자리를 내준 타일에는 <b>{end[2][0]:.0f}개</b>의 균열 픽셀이 있었다. 한 주기에 모델이 본 정답 균열 픽셀 노출은 <b>{abs(end[3][0])*100:.1f}% 감소</b>했다. 선택된 타일이 실제 손실 상위 25%에 든 비율은 첫 주기 {hist[hist[:,1]==1,2].mean()*100:.1f}%, 11번째 주기 {hist[hist[:,1]==11,2].mean()*100:.1f}%였다. 같은 후보를 무작위로 고른 기대값은 두 시점 모두 약 25%였다. 이 난이도는 짝지은 무작위 모델의 실제 손실로 채점했다.</p>
<p>공통 워밍업 모델 21개에서 다른 조건을 고정하고 배치 8장 중 한 장만 바꾸는 실험을 30쌍씩 재현했다. 아래 값은 교체한 타일 한 장의 평균이다.</p>
<table><thead><tr><th>실제 측정값 · 630쌍</th><th>원래 무작위 타일</th><th>고손실 예상 타일</th></tr></thead><tbody>
<tr><th>전체 손실 (BCE + Dice)</th><td>{t['total_loss'][0][0]:.3f}</td><td>{t['total_loss'][1][0]:.3f}</td></tr>
<tr><th>영역 겹침에 주는 벌점 (Dice 손실)</th><td>{t['dice'][0][0]:.3f}</td><td>{t['dice'][1][0]:.3f}</td></tr>
<tr><th>정답 균열 픽셀 수</th><td>{t['pixels'][0][0]:.0f}</td><td>{t['pixels'][1][0]:.0f}</td></tr>
<tr><th>균열 출력에 대한 손실 기울기의 절댓값 합</th><td>{t['positive_dlogit'][0][0]:.4f}</td><td>{t['positive_dlogit'][1][0]:.4f}</td></tr></tbody></table>
<p>고손실 예상 타일의 균열 픽셀 하나당 신호는 오히려 더 컸다. 관측한 전체 균열 픽셀 수로 나눈 값은 각각 {t['signal_per_foreground_pixel'][0][0]:.6f}, {t['signal_per_foreground_pixel'][1][0]:.6f}였다. 픽셀 수가 적어 합산된 신호가 줄었다. 이 수치는 출력 점수에 대한 미분이며, 전체 신경망의 가중치 변화는 다음 단계에서 따로 측정했다.</p></section>
<section><h2>기울기가 달라도 실제 가중치는 한동안 비슷한 방향으로 움직였다</h2>
<p>205개 파라미터 텐서의 <strong>3,714,401개 가중치</strong> 전부를 비교했다. 두 배치에서 나온 전체 기울기 방향의 유사도는 <b>{fmt(geom['raw'])}</b>였다. 과거 1차 모멘트를 제외하고 현재 기울기에 Adam의 크기 보정만 적용하면 <b>{fmt(geom['second_only'])}</b>, 실제 AdamW 업데이트에서는 <b>{fmt(geom['actual'])}</b>였다. 코사인 1은 두 방향이 같다는 뜻이다. 수치는 시드별 30쌍의 중앙값을 21개 시드에서 평균한 값이다.</p>
<p>실제 한 계수를 보면 작동 방식이 보인다. 첫 출발 모델의 429번째 업데이트에서 두 번째 인코더 단계의 입력 편향 31번 값은 <code>{example['before']}</code>였다. 타일 하나를 바꾸자 현재 기울기는 <code>{float(example['random_gradient']):+.7f}</code>에서 <code>{float(example['selected_gradient']):+.7f}</code>로 부호가 바뀌었다. 그래도 계수는 각각 <code>{example['random_after']}</code>, <code>{example['selected_after']}</code>로 <strong>양쪽 다 감소했다.</strong> 이전 기울기의 이동평균이 양수로 남아 있었기 때문이다. 이 한 쌍에서 현재 기울기 부호가 반대였던 {opt['opposed_gradients']:,}개 좌표 중 {opt['aligned_among_opposed']:,}개({100*opt['aligned_among_opposed']/opt['opposed_gradients']:.1f}%)가 같은 방향으로 업데이트됐다. 이 비율은 예시 한 쌍의 값이다.</p>
<details><summary>어려운 타일이 다른 사진에 주는 이득도 예측했나?</summary><p>각 쌍을 같은 가중치·Adam 상태·난수에서 시작했다. 무작위보다 얼마나 큰 손실을 가진 타일을 골랐는지와, 그 타일을 학습했을 때 가중치 변화로 다른 검증 사진의 균열·배경 예측확률 격차가 얼마나 더 벌어졌는지의 시드 내 순위상관은 평균 {fmt(rho)}였다(95% 구간 {bounds(rho,1,3)}). 이 국소 지표에서 손실 차이의 예측력은 제한적이었다. 모든 좌표에서 ‘검증 지표의 기울기 × 가중치 변화의 차이’를 합산한 1차 예측과 실제 가중치 교체 효과의 순위상관은 {fmt(d['rank_correlation']['taylor_to_swap'])}였다. 검증 정답을 쓰는 설명용 계산으로, 실제 샘플러의 성능을 뜻하지 않는다.</p>
<p><a href="data/coordinate-example.csv">텐서마다 고정한 좌표 205개의 값</a> · <a href="data/coordinate-example.npz">같은 업데이트 전 좌표의 실제 기울기와 변화량</a> · <a href="https://arxiv.org/abs/1412.6980">Adam의 원 논문</a></p></details></section>
<section><h2>한 번의 업데이트에서 관측한 이득을 분해했다</h2>
<p>이전 보고서의 <b>+0.031%p</b>는 다른 검증 타일에서 실제 균열과 배경에 준 평균 예측확률의 격차다. 배치 정규화(BatchNorm)는 가중치와 별도로 방금 본 배치의 평균·분산을 누적한다. 두 모델의 가중치와 이 통계값을 서로 바꾼 네 조합을 측정해, 한 타일 교체의 효과를 나눴다.</p>
<table><thead><tr><th>다른 검증 타일의 확률 격차</th><th>특징 선택 − 무작위</th><th>95% 구간</th></tr></thead><tbody>{local_table}</tbody></table>
<p>같은 가중치를 두고 통계값만 바꿔도 관측된 평균 이득이 재현됐다. 반면 가중치에 배정된 차이는 부호를 무시하면 평균 {fmt(local["abs_weights"],100,3)}%p로, 쌍마다 실제 움직임은 있었다. 표는 두 교환 순서를 평균해 상호작용을 반씩 배분한 결과다. 두 항의 구간은 따로 계산했다. 같은 진단 타일에서 워밍업 때 정한 판정 기준까지 넘긴 실제 균열 픽셀의 비율은 오히려 {fmt(local["fixed_recall"],100,3,True)}%p 변했다(95% 구간 {bounds(local["fixed_recall"])}%p). 평균 예측확률이 움직이는 것과 놓친 픽셀을 복구하는 것은 다르다. 이 진단만으로 4분 학습 뒤 재현율을 한 성분 탓으로 돌릴 수는 없다.</p>
<p><strong>균열 신호를 직접 키워도 봤다.</strong> {fg['changed']}/630쌍에서 골라 온 타일의 균열 픽셀 기울기 합이 더 작았다. 그때만 원래 타일의 합에 가까워지도록 최대 4배까지 키웠고, 배경과 나머지 7장에는 손대지 않았다. 선택한 타일에서의 확률 격차 이득은 쌍 전체 평균 {fmt(fg['selected_gap'],100,3,True)}%p였다. 같은 배율을 원래 무작위 타일에도 적용하면 {fmt(fg['random_gap'],100,3,True)}%p였다. 증폭의 상대 이득은 {fmt(boost_specific,100,3,True)}%p (95% 구간 {bounds(boost_specific)}%p)였다. 작은 균열 신호는 보정할 수 있지만, 그 보정이 고손실 타일에 특별히 유리하다는 근거는 없었다. 이 개입은 한 번의 업데이트에서 시험했다.</p></section>
<section><h2>누적하면 실제로 다른 모델이 됐다</h2>
<p>대표 시드 1009에서 무작위 {replay['n_steps'][0]:,}회, 특징 선택 {replay['n_steps'][1]:,}회의 업데이트를 끝까지 다시 수행했다. 같은 출발점에서 누적 가중치 변화의 코사인은 8스텝 {point(8):.3f}, 214스텝 {point(214):.3f}, 마지막 공통 관측점 {steps[-1]:,}스텝 {cosines[-1]:.3f}였다. 21쌍 전체의 실제 종료 체크포인트에서도 평균 {fmt(d['final_directions'])}였다. 마지막 픽셀 분류층의 누적 변화 방향은 평균 {fmt(d["groups"]["classifier"]["final_cos"])}로 비슷했지만, 인코더 네 단계는 0.28~0.34였다. 두 모델 사이의 최종 제곱거리 중 74.7%가 계수가 많은 인코더 3·4단계에 있었다. 계수당 차이는 오히려 1단계에서 더 컸다.</p>
<figure><img src="data:image/png;base64,{fig}" alt="왼쪽 그래프는 세 실행의 누적 가중치 변화 유사도, 오른쪽은 같은 업데이트 횟수에서 비교한 21쌍의 검증 재현율"><figcaption>왼쪽은 1개 시드에서 전체 학습, 2개 시드에서 첫 214회를 재현한 관측점이다. 오른쪽은 21쌍 전부에서 같은 업데이트 수로 비교할 수 있는 원래 검증 기록이다. 2,140스텝에서는 특징 선택이 약 10.3%p 앞섰지만, 사전에 고정한 종료 시점의 별도 평가 사진에서는 그 차이가 유지되지 않았다.</figcaption></figure>
<details><summary>어느 층에서 가장 크게 갈라졌나?</summary><div class="scroll"><table class="wide"><thead><tr><th>위치</th><th>가중치 비중</th><th>한 스텝 코사인</th><th>종료 코사인¹</th><th>최종 거리² 비중</th><th>계수당 RMS</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="small">¹ 공통 초기값에서 벗어난 방향끼리 비교했다. ² 거리 비중은 두 최종 모델의 전체 제곱거리에서 해당 층이 차지하는 비율이다. RMS는 계수 하나당 제곱 차이 평균의 제곱근으로, 층의 크기를 감안한다. 가중치 거리는 검출 기여도와 다른 양이다. <a href="data/tensor-summary.csv">205개 텐서 전체 표</a></p></details>
<details><summary>오탐률, 무작위 반복, 모델 구성요소를 통제한 결과</summary>
<p>평가 사진의 실제 배경 오탐률을 양쪽 모두 1%로 맞추는 사후 진단에서 재현율은 무작위 {fmt(ci['arms'][0],100,2)}%, 특징 선택 {fmt(ci['arms'][3],100,2)}%였다. 차이는 {fmt(ci['difference'],100,2,True)}%p(같은 사진에서 시드만 재표집한 95% 구간 {bounds(ci['difference'],100,2)}%p)였다. 이 임계값은 평가 정답으로 정했으므로 현장 배치 성능으로 쓰지 않는다.</p>
<p>같은 시드 안에서 인코더(사진 특징 추출부)와 디코더(픽셀 판정부)를 바꾸어 조합한 재현율은 ‘무작위 인코더 + 특징 선택 디코더’ {fmt(ci['arms'][1],100,2)}%, 역조합 {fmt(ci['arms'][2],100,2)}%였다. 혼합 모델은 두 부분을 함께 학습한 적이 없으므로 부품 하나의 독립적인 성능으로 해석하기 어렵다.</p>
<p>첫 5개 시드에서 반복 대상을 점수와 무관하게 섞어도, 무작위 기준 모델이 놓친 실제 균열 픽셀 중 새로 얻은 몫과 반대로 잃은 몫이 생겼다. 전체 정답 픽셀을 분모로 하면 셔플은 +{100*control[0,0]:.2f}%p와 −{100*control[0,1]:.2f}%p, 같은 5개 시드의 특징 선택은 +{100*control[1,0]:.2f}%p와 −{100*control[1,1]:.2f}%p였다. 따라서 가중치가 갈라지고 검출 위치가 바뀌었다는 사실만으로 특징 점수 고유의 이점을 추론하기 어렵다.</p></details></section>
<section><h2>연구 판단</h2><p>직전 손실에는 다음에 틀릴 타일을 찾는 정보가 남아 있었다. 그러나 이 선택 규칙은 작은 균열 타일에 학습 자리를 집중시켰고, 매번 다른 타일 한 장의 학습 기회를 사용했다. 그래서 <strong>샘플의 학습 가치는 대체되는 타일을 기준으로 측정해야 한다.</strong> 다음에 검증할 점수는 ‘얼마나 틀렸는가’에서 한 걸음 더 나아가, ‘이 타일이 대신 빠질 타일에 비해 다른 학습용 사진에서의 누락을 얼마나 더 줄일까’다. 이번 진단에서 검증 정답으로 측정한 효과는 실제 선택기에 제공하면 안 된다.</p>
<p class="small">범위는 S2DS·SegFormer-B0이다. 630쌍은 21개 공통 워밍업에서 각각 30번 분기한 통제 실험이다. 국소 지표의 95% 구간은 시드를 단위로 재표집하며, 최종 재현율의 주 비교는 사진·시드를 함께 재표집했다. 이 사후 분석은 최종 성능 차이가 정확히 0임을 증명하거나 DeepCrack·U-Net 팀 실험의 원인을 설명하지 않는다. 시드 1009의 전체 경로에서 원래 기록과 대조한 배치 내 양성 타일 손실의 최대 절대 오차는 {max(replay["original_loss_max"]):.2g}, 최종 가중치 좌표의 최대 절대 오차는 {max(v[0] for v in replay["end_errors"]):.2g}였다. 별도 630쌍 재현 로그와 원래 계산의 손실·예측확률 최대 절대 오차는 각각 {d['loss_fidelity']:.2g}, {d['probability_fidelity']:.2g}였다.</p></section>
<footer><a href="../최종보고서.html">원래 실험 보고서</a><a href="data/summary.json">전체 수치와 구간</a><a href="paired_steps.py">교체 실험 코드</a><a href="trajectory.py">순차 재현 코드</a><a href="data/repeat-control.json">점수 셔플 대조군</a></footer></main></body></html>'''
    (HERE/'파라미터_추적.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    generate()
