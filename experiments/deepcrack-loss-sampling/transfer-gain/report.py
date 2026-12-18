"""Render the Korean team handoff only from complete verified measurements."""
import json
from html import escape
from pathlib import Path

ROOT=Path(__file__).resolve().parent
read=lambda name:json.loads((ROOT/name).read_text())
def signed(x):
    return f'{x:+.2f}'.replace('-','−')
def bounds(q):
    return ' ~ '.join(map(signed,q))
def primary(row):
    return row['all']['same_test_fpr']
def table(head, rows):
    hdr=''.join(f'<th scope="col">{escape(x)}</th>' for x in head)
    body=''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{hdr}</tr></thead><tbody>{body}</tbody></table></div>'
def lead_sentence(x,what):
    lo,hi=x['paired_photo_95_ci_pp'][0]
    if lo>0:return f'{what} 선별 방식이 우세했다.'
    if hi<0:return f'{what} 무작위 호출이 우세했다.'
    return f'{what} 어느 방식이 우세한지 확정하기 어려웠다.'

def operating_section():
    if not (ROOT/'endpoint-operating.json').is_file():
        return ''
    ep=read('endpoint-operating.json')['evaluations']
    bce=read('endpoint-operating-vs-bce.json')['evaluations']['60']
    cost=read('cost-operating.json')
    rows=[]
    for name,d in [('60에포크 · 무작위 대비',ep['60']),
                   ('같은 시간 · 무작위 대비',ep['equal_downstream_time']),
                   ('60에포크 · BCE 점수 대비',bce)]:
        m=d['all']['same_test_fpr']
        rows.append([name,*[signed(x[0]) for x in m['delta_by_seed_pp']],signed(m['mean_delta_pp'][0]),
                     bounds(m['paired_photo_95_ci_pp'][0]),bounds(m['paired_photo_97_5_ci_pp'][0])])
    comparison=table(['추가 정책 · 시험 오탐률 0.60%','6101','8863','12011','평균 차이 %p','95% 구간','97.5% 구간'],rows)
    low=ep['60']['low_contrast']['same_test_fpr']
    family=ep['60']['filename_family_sensitivity']['all']
    selection=sum(d['downstream_components_s']['operating_gate']['natural_selection']-
                  d['downstream_components_s']['random']['natural_selection'] for d in cost.values())/len(cost)
    epochs=', '.join(str(cost[str(seed)]['budget_candidate_epoch']) for seed in (6101,8863,12011))
    return f"""<h2>오탐률에 맞춘 선택 기준도 검증했다</h2>
<p>중간 검증에서 손실 감소와 고정 오탐률 재현율의 차이가 관찰돼, 시험 결과를 열기 전에 추가 정책을 고정했다. 타일 후보를 고르는 방법은 그대로 두고 어느 배치에 교체를 쓸지 결정할 때만 목표를 바꿨다. 학습 원본 12장에서 배경 오탐률 0.6%를 유지할 때의 미세균열 누락 감소량을 추정한다. 같은 세 시드의 무작위 대조군과 비교했다. 두 선택 기준을 함께 검토했으므로 사진 재표집 97.5% 구간도 표시한다.</p>{comparison}
<p>무작위 대비 60에포크 저대비 재현율 차이는 {signed(low['mean_delta_pp'][0])}%p(97.5% 구간 {bounds(low['paired_photo_97_5_ci_pp'][0])})였다. 전체 시험 사진을 60개 파일명 계열로 묶어 다시 계산한 97.5% 구간은 {bounds(family['paired_filename_family_97_5_ci_pp'])}%p였다. 두 가지 목표의 기울기를 모두 계산한 선별 정책의 추가 채점 비용은 무작위 대비 시드당 평균 {selection:+.1f}초였다. 실측 무작위 예산 안에 완료한 에포크는 시드 순서대로 {epochs}였다. 추가 정책은 별도 시간대에 실행해 기기 부하의 영향도 포함한다. <a href="operating-protocol.md">추가 정책 설계</a> · <a href="endpoint-operating.json">추가 정책 검증</a> · <a href="endpoint-operating-vs-bce.json">두 점수 직접 비교</a></p>"""

def persistence():
    r=read('retention.json')
    covered=read('coverage.json')['seeds']
    extra=read('retention-contrast.json')
    rows=[]
    for h in ('0','8','32'):
        vs=[r['seeds_conditional'][str(s)][h]['recall_advantage_over_lottery_pp']['mean'] for s in r['seeds']]
        pooled=r['pooled_per_pair'][h]['recall_advantage_over_lottery_pp']
        rows.append([h,*map(signed,vs),signed(sum(vs)/len(vs)),f"{pooled['positive']} / {r['eligible_pairs']}"])
    trajectory=table(['이후 동일 업데이트 횟수','6101 (%p)','8863 (%p)','12011 (%p)','세 시드 평균 (%p)','선별 우세 쌍'],rows)
    total=sum(g['training_presentations'] for g in covered.values())
    changed=sum(g['actual_id_differences'] for g in covered.values())
    return f"""<h2>한 스텝의 이득은 얼마나 남았나</h2>
<p>둘째 에포크의 {r['all_epoch2_pairs']}쌍 중 이후 32개 배치가 남은 {r['eligible_pairs']}쌍 전부를 같은 출발 상태에서 두 번 학습했다. 한 경로는 예상 이득이 큰 배치, 다른 경로는 나머지 배치에 교체를 썼다. 이후 완전히 같은 배치와 증강을 주며 검증 원본 30장의 재현율을 측정했다. 두 경로 차이의 절반이 두 배치 사이에서 무작위 추첨할 때 대비 이득이다. 모든 행에서 오탐률은 0.6%다.</p>{trajectory}
<p>교체 직후 세 시드에서 모두 양수였던 평균 이득은 8회 추가 업데이트 뒤 세 시드에서 모두 음수가 됐다. 32회 뒤에는 시드별 방향도 갈렸다. 직후와 32회 후에 재현율 차이의 부호가 같았던 것은 {extra['same_sign_0_to_32']}/{extra['pairs']}쌍이었다. 두 가중치 벡터 사이의 거리 중앙값은 같은 시간 동안 {extra['median_full_weight_distances_at_0_8_32'][0]:.3f}에서 {extra['median_full_weight_distances_at_0_8_32'][2]:.3f}로 커졌다. 선택의 흔적이 가중치에는 남았어도 검출 이득의 방향은 유지되지 않은 것이다. 이 재생 구간은 서로 겹치며, 둘째 에포크에서 확인한 지속효과다. 전체 학습에서 실험군과 대조군의 타일 ID가 실제 달랐던 자리도 {total:,}회 중 {changed}회({100*changed/total:.3f}%)였다. 개입 횟수 자체를 바꾼 실험은 별도로 하지 않았으므로 작은 개입량이 최종 결과의 원인이라고 단정할 수 없다. <a href="retention.json">지속효과 재생</a> · <a href="coverage.json">타일 노출 전수 검산</a></p>"""


def build():
    ep=read('endpoint.json')
    cost=read('cost.json')
    mech=read('transfer-audit.json')
    seeds=ep['seeds'];assert seeds==[6101,8863,12011] and ep['arms']==['random','ranked']
    final=ep['evaluations']['60'];budget=ep['evaluations']['equal_downstream_time']
    a,b=primary(final),primary(budget)
    ci=a['paired_photo_95_ci_pp'][0];ci_b=b['paired_photo_95_ci_pp'][0]
    decision=(f"같은 호출 횟수로 60에포크를 학습했을 때 미세균열 재현율 차이는 {signed(a['mean_delta_pp'][0])}%p였다. "
        f"{lead_sentence(a,'시험 오탐률 0.60%에서')} 같은 학습 시간으로 맞추면 차이는 {signed(b['mean_delta_pp'][0])}%p였다(95% 구간 {bounds(ci_b)}).")
    override=ROOT/'conclusion-ko.txt'
    if override.is_file():decision=override.read_text().strip()
    obs=mech['groups']['all']
    live=obs['chronological'];frozen=obs['frozen'];path=obs['path']
    recall=path['chronological_matched_fpr_recall']
    assert all(f'{s}:{e}' in mech['coverage'] for s in seeds for e in (2,4,12,24,40,54))
    n=live['pairs']
    final_rows=[]
    for i,seed in enumerate(seeds):
        rand, ranked=a['seed_arm_estimates_pct'][i]
        e=budget['epochs_by_seed_arm'][str(seed)]['ranked']
        final_rows.append([str(seed),f'{rand[0]:.2f}%',f'{ranked[0]:.2f}%',signed(a['delta_by_seed_pp'][i][0]),str(e),signed(b['delta_by_seed_pp'][i][0])])
    result=table(['학습 시드','무작위 재현율','선별 재현율','차이 %p','같은 시간의 선별 에포크','같은 시간 차이 %p'],final_rows)
    sub=final['low_contrast']['same_test_fpr']
    fam=final['filename_family_sensitivity']['all']
    nonoverlap=final['filename_family_sensitivity']['no_train_prefix_overlap']
    cal=final['all']['validation_calibrated'];valFPR=[sum(v[j][2] for v in cal['seed_arm_estimates_pct'])/len(seeds) for j in (0,1)]
    all_rows=[]
    for label, x in [('전체 237장 · 같은 60에포크',a),('전체 237장 · 같은 시간',b),('저대비 59장 · 같은 60에포크',sub)]:
        all_rows.append([label,signed(x['mean_delta_pp'][0]),bounds(x['paired_photo_95_ci_pp'][0])])
    all_rows.extend([['파일명 계열 60개 단위로 재추출',signed(fam['mean_delta_pp']),bounds(fam['paired_filename_family_95_ci_pp'])],
                     ['학습과 파일명 계열이 겹치지 않는 원본 218장',signed(nonoverlap['mean_delta_pp']),bounds(nonoverlap['paired_filename_family_95_ci_pp'])]])
    intervals=table(['선별 − 무작위 · 시험 오탐률 0.60%','재현율 차이 %p','95% 구간 %p'],all_rows)
    timing=[]
    for s in seeds:
        d=cost[str(s)]; c=d['downstream_components_s']
        timing.append([str(s),f"{d['shared_full_reference_and_warm_fit_selection_s']/60:.1f}",
            *[f"{d['downstream_epoch2_to_60_s'][arm]/60:.1f}" for arm in ep['arms']],
            *[f"{c[arm]['selection']:.1f}" for arm in ep['arms']],f"{c['ranked']['natural_selection']-c['random']['natural_selection']:+.1f}"])
    times=table(['시드','공통 기준 학습·순위 생성 분','무작위 학습+선택 분','선별 학습+선택 분','무작위 계측 채점 초','선별 계측 채점 초','실사용 추가 채점 초'],timing)
    blocks=path['projected_step_norm_relative_error_quantiles']
    secondary=operating_section()
    retention=persistence()
    body=f"""<h1>어떤 타일로 학습해야 다른 사진의 미세균열을 더 잘 찾을까?</h1>
<p class="lead">{escape(decision)}</p>
<h2>이전 실험에서 바꾼 점</h2>
<p>이전 두 시드에서 처음 타일 하나를 교체하자 전후 업데이트 차이 제곱합의 67.4%와 79.4%가 가장 깊은 인코더 블록과 첫 디코더 블록에서 발생했다. 당시 후보를 평가하는 데 사용한 마지막 디코더·출력층 비중은 0.080%와 0.047%였다. 실제 업데이트 후 다른 학습 사진의 손실 감소는 별도 검증 사진의 손실 감소와 순위상관 0.70·0.71을 보였다. 그래서 이번에는 전체 가중치가 움직일 방향과 그 움직임이 다른 학습 사진에 줄 효과를 스텝 전에 계산했다.</p>
<p>기본 타일과 대안 타일 각각에 대해 지금의 AdamW 상태에서 다음 가중치 변화량을 예측한다. 두 변화량의 차이를 다른 원본 학습 사진의 손실 기울기에 투영해, 타일 교체 시 가는 균열·주변 배경의 균형 손실이 얼마나 더 감소할지 추정한다. 채점에는 기존 학습 마스크를 쓰고 검증·시험 사진은 제외한다. 이 근사는 가중치의 1차 효과를 계산하므로 배치 정규화 통계 변화와 손실 곡면의 휘어짐이 실제값에 차이를 만들 수 있다.</p>
<h2>학습 전에 이득이 큰 배치를 알아봤나</h2>
<p>세 시드에서 2·4·12·24·40·54에포크에 걸쳐 총 {n}쌍을 비교했다. 같은 시간 구간의 두 배치가 한 쌍이고 두 정책 모두 매 쌍 한 번만 타일을 교체했다. 양쪽 모두 선택한 배치에서 같은 방법으로 대안 타일을 골랐다. 차이는 교체할 배치를 예상 이득으로 고르는지, 무작위 추첨으로 고르는지였다.</p>
<p>점수를 계산한 시점으로 모델을 고정해 두 선택을 각각 실제 실행하자, 높은 점수를 받은 쪽의 검증 손실 감소가 더 컸던 경우는 {frozen['wins']}/{n}쌍이었다. 각 배치가 원래 등장하는 시점의 상태에서 재검사하면 {live['wins']}/{n}쌍이었다. 실제 손실 감소량과 예상치의 순위상관은 {live['absolute_gain']['rho']:.3f}, 무작위 선택 대비 평균 추가 손실 감소량은 {live['mean_lift_vs_lottery']:+.6f} BCE였다. 손실은 균열과 주변 배경의 이진 교차 엔트로피(BCE)로 측정했다. 감소량을 수치로 예측한 평균 절대오차는 {live['absolute_gain']['mean_absolute_error']:.5f}로, 이득을 항상 0으로 예측한 경우({live['absolute_gain']['zero_predictor_mae']:.5f})보다 컸다. 어느 배치가 더 나은지 가리는 순위에는 신호가 있었지만, 예상 감소량 자체는 잘 보정되지 않았다.</p>
<p>예측한 두 업데이트 차이의 크기와 실제 가중치 변화 차이를 대조한 상대 오차 중앙값은 {blocks[0]:.1e}였다. 실제 검증 손실 감소량과 같은 오탐률에서의 한 스텝 검증 재현율 변화 사이의 순위상관은 {recall['actual_bce_vs_recall_offer_rho']:.3f}였다. 가중치 이동을 추정하는 정확도, 다른 사진의 손실 감소, 최종 픽셀 검출은 각각 따로 측정했다.</p>
{retention}
<h2>60에포크 후 처음 보는 사진에서도 좋아졌나</h2>
<p>DeepCrack U-Net을 새 시드 세 개에서 두 정책으로 학습했다. 시험 원본 237장의 배경 픽셀 중 0.60%를 오탐하는 공통 지점에서, 정답상 폭 3픽셀 이하인 균열 픽셀의 검출률을 비교했다. 양쪽의 오탐률이 정확히 같도록 인접 점수 임계값 사이를 보간했다.</p>{result}{intervals}
<p>세 시드를 고정한 채 같은 시험 사진을 4,000회 짝지어 재추출하고 매번 양쪽 임계값을 다시 맞췄다. 마지막 두 행은 비슷한 이름을 가진 사진을 묶어 재추출했다. 이 구간은 새로운 학습 시드나 다른 도로에서의 변동까지 추정하지 않는다. 시험 자료는 이전 프로젝트와 같은 코호트다.</p>
<p>현장 운용처럼 검증 원본 30장으로 임계값을 정한 뒤 그대로 적용하면 평균 시험 오탐률은 무작위 {valFPR[0]:.3f}%, 선별 {valFPR[1]:.3f}%였다. 이때 재현율 차이는 {signed(cal['mean_delta_pp'][0])}%p였다.</p>
<h2>추가 계산을 포함한 비용</h2>{times}
<p>무작위 정책은 추첨한 배치만 채점해도 된다. 실제 실험에서는 비교 검증을 위해 무작위 정책에서도 양쪽을 모두 채점했다. 표의 학습+선택 시간은 배포 시 필요한 연산만 계측해 합산한 값이다. 공통 기준 학습은 별도 열에 표시했다. 같은 시간 비교에서는 무작위 60에포크 예산 안에 완료되는 가장 늦은 선별 체크포인트를 성능 조회 전에 정했다. 가상 업데이트 검증·시험 평가·파일 저장은 두 정책의 실사용 비용에서 제외했다.</p>
{secondary}
<p class="links"><a href="protocol.md">실험 설계</a> · <a href="old-diagnosis/findings.md">이전 파라미터 진단</a> · <a href="transfer-audit.json">업데이트별 검증 집계</a> · <a href="endpoint.json">시험 결과</a> · <a href="cost.json">계산 시간</a></p>"""
    css="""*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#172a2b;font:16px/1.7 -apple-system,BlinkMacSystemFont,'Apple SD Gothic Neo',sans-serif}main{max-width:1000px;margin:auto;padding:42px 38px 60px;background:#fff}h1{font-size:clamp(29px,4vw,42px);line-height:1.26;letter-spacing:-.04em;margin:10px 0 23px}h2{font-size:22px;margin:34px 0 8px}p{margin:9px 0}.lead{background:#e7f4ef;border-left:4px solid #197056;padding:16px 18px;font-weight:650}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:11px 0}th,td{text-align:right;padding:8px 10px;border-bottom:1px solid #dbe2dd;white-space:nowrap}th{background:#f0f5f2;font-size:13px}td:first-child,th:first-child{text-align:left}.links{margin-top:25px}a{color:#166250}@media(max-width:640px){main{padding:25px 16px}}"""
    return '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>미세균열 타일의 업데이트 이득 검증</title><style>'+css+'</style><main>'+body+'</main></html>'

if __name__=='__main__':
    (ROOT/'실험결과.html').write_text(build())
