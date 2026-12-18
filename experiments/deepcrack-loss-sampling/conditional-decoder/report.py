"""Create the short team handoff from recorded batch decisions and paired endpoints."""
import json
from pathlib import Path
from statistics import mean
from html import escape

ROOT = Path(__file__).resolve().parent
read = lambda file: json.loads((ROOT/file).read_text())
def signed(v):
    return f'{v:+.2f}'
def ci(values):
    return ' ~ '.join(map(signed, values))
def table(labels, rows):
    th = ''.join(f'<th scope="col">{escape(x)}</th>' for x in labels)
    tr = ''.join('<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in row)+'</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'
def report():
    st, bn = read('classification.json'),read('bn-preview-summary.json')
    old, new = st['development'],st['fresh']
    names = dict(cheap='19개 특징으로 호출',simple='직전 손실이 낮을 때 호출',rich='디코더 점수까지 본 예측')
    get = lambda s,t: new[str(s)]['comparisons'][t]
    comparisons = [old['pooled']['difference'],new['pooled']['difference']]
    features = [('직전 에포크의 배치 평균 손실','batch_prior_loss',1,'.3f',''),
                ('평균 에포크','epoch',1,'.2f',''),
                ('대안과 무작위 후보의 가는 균열 비율 차이','alternative_minus_random_thin_fraction',100,'+.2f','%p'),
                ('배치의 균열 면적 비율','batch_crack_fraction',100,'.2f','%')]
    rows = [[label, *[format(x*factor,fmt)+unit for group in comparisons for x in group[key]]]
            for label,key,factor,fmt,unit in features]
    wins=get('pooled','cheap')['positives']
    losses=get('pooled','cheap')['n']-wins
    which = table(['업데이트 전 특징','기존 디코더 92승','기존 무작위 92승',
                    f'새 디코더 {wins}승',f'새 무작위 {losses}승'],rows)
    outof = table(['점수','시드 2027 AUC','시드 4051 AUC','통합 AUC [95% 구간]','같은 시드·에포크 안 AUC'],
        [[n,*[f"{get(s,t)['auc']:.3f}" for s in (2027,4051)],
          f"{get('pooled',t)['auc']:.3f} [{st['fresh_cluster_intervals'][t][0][0]:.3f}, {st['fresh_cluster_intervals'][t][0][1]:.3f}]",
          f"{get('pooled',t)['auc_within_epoch']:.3f}"] for t,n in names.items()])
    end = read('endpoint.json')['epochs_results']['60']
    end.update(read('endpoint-matched-calls.json')['epochs_results']['60'])
    if (ROOT/'endpoint-with-preview.json').is_file():
        end.update(read('endpoint-with-preview.json')['epochs_results']['60'])
    end.update(read('endpoint-matched-calls.json')['epochs_results']['60'])
    labels = {'hard':'고손실 후보 무작위','early':'초반 항상 디코더','gate':names['cheap'],'simple':names['simple'],'preview':'BN 미리보기 통과 시 적용','randomgate':'같은 횟수로 무작위 호출','randomgate':'같은 횟수로 무작위 호출'}
    health = end['early_minus_hard']['all']
    results = [[labels['hard'],*[f'{v[0][0]:.2f}%' for v in health['per_seed_percent']],'기준','기준']]
    for arm in ('early','gate','simple','randomgate','preview'):
        if arm+'_minus_hard' not in end: continue
        comp=end[arm+'_minus_hard']['all'];sens=comp.get('matched_observed_test_fpr')
        results.append([labels[arm],*[f'{v[1][0]:.2f}%' for v in comp['per_seed_percent']],
            f"{signed(comp['mean_delta_pp'][0])} [{ci(comp['paired_photo_ci_pp'][0])}]",
            f"{signed(sens['mean_recall_delta_pp'])} [{ci(sens['refit_photo_ci_recall_pp'])}]" if sens else '—'])
    endpoint = table(['2~5에포크 선택 방식','2027 재현율','4051 재현율','무작위 대비 차이 %p [95%]','시험 오탐률까지 일치시킨 차이 %p [95%]'],results)
    use = st['usage']
    times = []
    for arm in ('hard','early','gate','simple'):
        u=[use[str(s)][arm] for s in (2027,4051)]
        c=sum(v['competitive'] for v in u);n=sum(v['invoked'] for v in u)
        times.append([labels[arm],f'{n} / {c}' if c else '0',
            f"{mean(v['selection_sec'] for v in u):.1f}초", f"{mean(v['fit_sec']+v['selection_sec']+v['common_sec'] for v in u)/60:.2f}분"])
    if 'preview_minus_hard' in end:
        rr=[[read(str(f.relative_to(ROOT))) for f in sorted((ROOT/str(s)).glob('preview-epoch-*.json'))] for s in (2027,4051)]
        times.append([labels['preview'],'제안 계산 후 선별',f"{mean(sum(v['selection_sec'] for v in run) for run in rr):.1f}초",
         f"{mean(sum(v['fit_sec']+v['selection_sec']+v['common_sec'] for v in run) for run in rr)/60:.2f}분"])
    costs=table(['방식','대안이 있는 배치 중 기울기 호출','선택 시간 / 시드','학습+선택 시간 / 시드'],times)
    same = end['gate_minus_randomgate']
    checks = []
    for left, label in [('gate_minus_hard','19개 특징 − 고손실 무작위'),('gate_minus_randomgate','19개 특징 − 같은 횟수 무작위 호출'),('gate_minus_early','19개 특징 − 항상 디코더')]:
        for group, desc in [('all','전체 237장'),('low_contrast','저대비 59장')]:
            val=end[left][group]['matched_observed_test_fpr']
            checks.append([label,desc,*[signed(x) for x in val['per_seed_recall_delta_pp']],signed(val['mean_recall_delta_pp']),ci(val['refit_photo_ci_recall_pp'])])
    subgroup = table(['비교 · 시험 실측 오탐률 일치','시험 사진','2027 차이 %p','4051 차이 %p','평균 %p','95% 구간'],checks)
    changed=total=0
    for seed in (2027,4051):
        for e in range(2,6):
            rec=read(f'{seed}/randomgate-epoch-{e:02}.json')
            x,y=set(rec['calls']),set(rec['reference_calls'])
            assert all(sum(i//45==k for i in x)==sum(i//45==k for i in y) for k in range(3))
            total+=len(x);changed+=len(x-y)
    n=get('pooled','cheap')['n']; wins=get('pooled','cheap')['positives']
    g=get('pooled','cheap'); b=bn['new']
    # The conclusion is written after checking the raw intervals.
    conclusion=(ROOT/'conclusion.txt').read_text().strip()
    html=f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>디코더 기울기가 도움이 될 배치를 미리 고를 수 있을까?</title><style>
    *{{box-sizing:border-box}}body{{font:16px/1.7 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif;color:#152d37;background:#f5f7f6;margin:0}}main{{max-width:1000px;margin:auto;padding:45px 36px 60px;background:white}}h1{{font-size:clamp(29px,5vw,44px);line-height:1.23;letter-spacing:-.045em;margin:10px 0 24px}}h2{{font-size:23px;margin:40px 0 10px;line-height:1.4}}p{{margin:9px 0}}.lead{{border-left:4px solid #137766;background:#eef7f3;padding:15px 19px;font-weight:650}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;margin:10px 0}}td,th{{padding:9px 11px;text-align:right;border-bottom:1px solid #dce2df;white-space:nowrap;font-variant-numeric:tabular-nums}}td:first-child,th:first-child{{text-align:left}}th{{font-size:13px;color:#345449;background:#eef3ef}}small{{color:#455b59}}a{{color:#116859}}@media(max-width:630px){{main{{padding:25px 16px}}}}@media print{{main{{padding:0;max-width:none}}h2{{break-after:avoid}}table{{font-size:11px}}td,th{{padding:5px}}}}</style>
    <main><h1>디코더 기울기가 도움이 될 배치를 미리 고를 수 있을까?</h1><p class="lead">{escape(conclusion)}</p>
    <h2>같은 배치에서 승패를 어떻게 알았나</h2><p>DeepCrack 도로 사진의 가는 균열 픽셀을 찾는 U-Net을 학습했다. 고손실로 예상되는 타일 중에서 무작위로 고른 타일과 디코더 기울기가 고른 타일이 달랐던 모든 배치를 다시 실행했다. 동일한 가중치·옵티마이저·증강에서 각각 한 번 업데이트하고, 검증 원본 30장의 가는 균열과 주변 배경 손실이 더 낮은 쪽을 승자로 정했다. 한 배치의 승리는 이 한 스텝에 관한 판정이다.</p>
    <h2>기존 92승·92패에서 무엇이 달랐나</h2>{which}
    <p>디코더가 이긴 배치에서 직전 손실은 낮았고 학습 시점은 늦었다. 대안에 가는 균열이 더 많다는 차이는 307번 시드에서는 보였지만 919번에서는 방향이 바뀌었다. 새 두 시드에서는 디코더 승리 배치의 직전 손실이 오히려 높았다. 직전 손실은 각 시드에서 공통으로 만든 기준 학습 기록에서 가져왔다. 균열 비율·명암 특징에는 기존 학습 마스크를 사용했다.</p>
    <h2>새 시드에서 승자를 맞혔나</h2><p>배치 구성과 직전 손실 등 19개 특징으로 승자를 예측하는 규칙, 직전 평균 손실이 0.915 미만일 때 호출하는 단순 규칙을 기존 184배치로 고정했다. 새 시드에서는 두 선택이 실제로 달라진 {n}개 배치 중 디코더가 {wins}번 이겼다. AUC는 임의로 뽑은 승리 배치에 패배 배치보다 높은 점수를 줄 확률이다. 무작위 순위의 기준은 0.5다.</p>{outof}
    <p>19개 특징 규칙이 디코더 사용을 권한 {g['accept']}건 중 실제 승리는 {g['accepted_wins']}건이었다. 사용을 권하지 않은 배치에서도 {g['rejected_wins']}번 디코더가 이겼다. 이 수치는 항상 디코더 정책이 도달한 동일 모델 상태에서 비교했다.</p>
    <p>별도 진단으로 후보를 순전파해 배치 정규화(BN)의 이동 평균·분산만 임시로 바꿔 보았다. 다른 학습 원본 12장의 손실이 줄어들 후보를 고른 결과, 새 시드 AUC는 {bn['2027']['roc_auc']:.3f} / {bn['4051']['roc_auc']:.3f}, 결정 정확도는 {b['accuracy']*100:.1f}%였다. 이 진단은 기울기 제안을 계산한 뒤 가중치를 업데이트하기 전에 수행했다.</p>
    <h2>각 정책으로 60에포크를 학습한 결과</h2><p>각 새 시드에서 첫 에포크는 공통이었다. 2~5에포크에만 선택 방식을 바꾸고, 6~60에는 타일·순서·증강을 일치시켰다. 각 정책은 자신의 모델 상태에서 선택했다. 검증 사진으로 배경 오탐률 0.6%에 해당하는 임계값을 정한 뒤, 시험 원본 237장에서 폭 3픽셀 이하로 추정한 균열의 재현율을 측정했다.</p>{endpoint}
    <p><small>95% 구간은 같은 시험 사진을 함께 재추출한 결과다. 마지막 열에서는 실제 시험 오탐률도 정확히 맞추고 재추출마다 임계값을 다시 추정했다. 두 시드 모두 같은 원본 분할을 사용했다. 구간에는 다른 학습 시드나 다른 도로에 대한 불확실성이 포함되지 않는다.</small></p>
    <h2>호출 횟수가 같아도 선별 기준이 유리했나</h2><p>네 정책의 결과를 본 뒤, 기울기를 쓴 <b>횟수</b>와 <b>어느 배치에 썼는지</b>를 분리하는 추가 대조군을 두었다. 매 에포크의 45배치 구간 안에서 호출 횟수를 정확히 맞추고 위치만 무작위로 정했다. 이 추가 대조는 두 시드의 초기 결과를 확인한 뒤 실행한 탐색적 검증이다. 실제 두 정책의 호출은 각각 {total}번이었고, 그중 {changed}번의 위치가 달랐다. 검증에서 정한 임계값을 그대로 적용하면 조건부 방식이 이 대조군보다 +0.70%p 높았다(사진 재표집 95% 구간 +0.23~+1.22). 아래는 시험 사진의 배경 오탐률까지 맞춘 비교다. 저대비군은 실험 전에 정한 가는 균열 포함 사진 중 명암 차이가 작은 하위 4분의 1이다.</p>{subgroup}<p>저대비 59장에서 고손실 무작위 대비 +1.94%p였다. 호출 수를 맞춘 대조군과 비교하면 +0.71%p로 작아졌고 두 시드의 차이는 반대 방향이었다. 저대비 사진에서 얻은 이득 중 얼마가 이 선별 규칙 덕분인지는 추가 검증이 필요하다.</p>
    <h2>기울기 계산을 얼마나 줄였나</h2>{costs}<p><small>맥북 MPS 실측. 시간은 두 시드 평균이며 비교에 공통인 워밍업·후보 순위 생성, 연구용 반사실 평가 및 시험 평가는 제외했다. 네 정책은 같은 기기에서 배치마다 실행 순서를 바꿔 비교했다.</small></p>
    <p><a href="protocol.md">사전 실험 설계</a> · <a href="development.json">기존 184배치의 특징과 승패</a> · <a href="fresh-batches.json">새 시드에서 선택이 달랐던 모든 배치</a> · <a href="classification.json">분류와 호출 통계</a> · <a href="endpoint.json">시드·저대비군별 최종 지표</a> · <a href="bn-preview-summary.json">BN 진단</a> · <a href="endpoint-matched-calls.json">호출 횟수 일치 대조</a></p></main></html>"""
    (ROOT/'실험결과.html').write_text(html)
if __name__=='__main__':report()
