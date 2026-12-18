"""Data-driven study controller. All choices are made using training and validation only."""
import itertools
import math
from branch import run
from epoch_audit import summarize
from core import *
from evaluate_locked import evaluate_pair
from mechanism import intervention

START=(ART/'warm-241-1.npz').stat().st_birthtime-23
TARGET=START+6*3600
DECISIONS=ART/'decisions.jsonl'
COST=240
WARM=2

def note(reason,**evidence):
    rec=dict(at=time.strftime('%Y-%m-%d %H:%M:%S %Z'),reason=reason,**evidence)
    if DECISIONS.exists():
        for line in DECISIONS.read_text().splitlines():
            prior=json.loads(line)
            if prior.get('reason')==reason and {k:v for k,v in prior.items() if k not in ('at','reason')}==json.loads(json.dumps(evidence)):
                return
    stream(DECISIONS,rec); print(rec['at'],reason,flush=True)

def arm(seed,policy,rate,secs,lr,warm=2):
    code=f"s{seed}-w{warm}-{policy}-p{round(100*rate):02d}-t{secs}-lr{round(lr*100)}"
    run(seed,warm,policy,rate,secs,code,lr)
    return code

def audit_pair(left,right):
    a,b=(summarize(ART/l) for l in (left,right))
    return {'random':a,'candidate':b,'delta_recall':b['endpoint']-a['endpoint'],
            'delta_curve':b['curve']-a['curve'],'delta_iou':b['iou']-a['iou'],
            'delta_probe':b['probe_gap_delta']-a['probe_gap_delta']}

def merit(pair):
    # Endpoint is primary. Penalize a sharp fall in consistency or IoU in discovery.
    return .7*pair['delta_recall']+.3*pair['delta_curve']+min(0,pair['delta_iou']+.005)

def compare(seed,policies,rate,secs,lr,warm=2):
    keys=list(dict.fromkeys(['random',*policies]))
    results={}
    order=rng_for(seed,secs,2).permutation(keys)
    for pol in order:
        results[str(pol)]=arm(seed,str(pol),0 if pol=='random' else rate,secs,lr,warm)
    return {p:audit_pair(results['random'],results[p]) for p in policies}

def write_report(summary,lock,ctrl):
    points=np.array(summary['mean_delta'])*100
    lo=np.array(summary['ci_low'])*100;hi=np.array(summary['ci_high'])*100
    passed=lo[0]>0 and points[0]>=2 and points[1]>=-.5 and points[2]<=.25
    msg=('사전 정의한 효율 개선 조건을 충족했다.' if passed else
         '신뢰구간 상한이 +2%p 미만이었다. 이 조건에서는 목표 크기의 이득을 뒷받침하지 않는다.' if hi[0]<2 else
         '실용적 개선의 판정 조건을 충족하지 못했다. 불확실성 구간 안에 가능한 효과가 남는다.')
    rows=['# 직전 실패 특징을 이용한 샘플링 실험 결과','',msg,'',
          f"최종 정책은 {lock['policy']}, 우선 배정 {lock['rate']:.0%}, 최소 무작위 워밍업 {lock['warm']}에포크(검증 재현율 60% 전환 기준), 워밍업 후 학습률 {3e-4*lock['lr']:.2g}였다. 시드 {summary['n_seeds']}개, 분기 후 각 {lock['seconds']}초를 배정했다.",
          f"학습에서 제외한 원본 패치 {summary['n_patches']}개 중 가는 균열이 포함된 패치는 {summary['n_thin_patches']}개였다. 같은 사진에서 두 모델의 픽셀 개수를 짝지어 비교했다.",'',
          '| 지표 | 무작위 평균 | 적응 평균 | 차이 (%p) | 짝지은 95% 구간 (%p) |','|---|---:|---:|---:|---:|']
    for i,key in enumerate(summary['metrics']):
        av=[100*np.mean([pair[j]['metrics'][key] for pair in summary['arms']]) for j in (0,1)]
        rows.append(f'| {key} | {av[0]:.2f}% | {av[1]:.2f}% | {points[i]:+.2f} | {lo[i]:+.2f} ~ {hi[i]:+.2f} |')
    rows+=['',f"전체 소요 시간 {(time.time()-START)/3600:.2f}시간. 이 결과는 S2DS 콘크리트 표면과 SegFormer-B0에 한정된다. 새로운 촬영 현장이나 다른 모델에서의 재현성은 미검증이다.",'',
           '[실험별 의사결정](runs/decisions.jsonl) · [확정한 정책](runs/lock.json) · [시드별 평가](runs/confirmation-test.json)']
    (ROOT/'결과.md').write_text('\n'.join(rows)+'\n')

def main():
    while not (ART/'pilot-shuffle'/'result.json').exists():time.sleep(10)
    pilot=audit_pair('pilot-random','pilot-hard')
    shuffled=audit_pair('pilot-shuffle','pilot-hard')
    unstable=(pilot['random']['high']-pilot['random']['low']>.15 or pilot['random']['probe_gap_delta']<-.003)
    lr=.25 if unstable else 1.
    note('동일 체크포인트에서 기준선 자체의 검증 진폭과 파라미터 변화가 커서, 양쪽에 같은 감소 학습률을 적용해 안정성을 비교한다.' if unstable else '무작위 기준선이 안정적이므로 학습률을 유지한다.',
         pilot=pilot,score_information=shuffled,proposed_lr_multiplier=lr)
    stable=arm(241,'random',0,105,lr)
    base=summarize(ART/stable)
    if lr!=1 and base['curve']<pilot['random']['curve']-.01:lr=1.
    note('무작위 검증곡선과 실제 헤드·인코더 변화량 비교 후 공통 학습률을 결정했다.',stable=base,initial=pilot['random'],chosen_lr=lr)
    # A high loss can encode foreground sparsity. Compare raw and conditional difficulty.
    fork=intervention(241,2,lr)['summary']
    note('7개 타일·Adam 상태·난수를 고정하고 한 타일만 교체한 실제 업데이트를 비교했다.',one_step=fork)
    policies=['hard','residual']
    first={}
    for s in [307,313,317]:
        first[s]=compare(s,policies,.12,150,lr)
        note('동일 시드에서 원래 손실과 면적 조건부 손실을 비교했다.',seed=s,outcomes=first[s])
    def score(pol): return np.median([merit(v[pol]) for v in first.values()])
    best=max(policies,key=score)
    probe=float(np.median([v[best]['delta_probe'] for v in first.values()]))
    # If updates do not raise the thin/background gap, prioritize errors showing progress.
    alt='progress' if probe<=0 or score(best)<.02 or fork['favorable']<fork['n']/2 else 'moderate'
    note('다음 비교에서 같은 반복 예산으로 오류의 학습 가능성을 분리한다.',initial_winner=best,validation_merit=float(score(best)),probe_gap_delta=probe,next_policy=alt)
    shortlist=[best,alt]
    if score(best)<.02 or probe<=0:
        shortlist.append('gradient')
        note('하위군의 손실 크기만으로 검증 이득이 안정되지 않아, 다른 사진의 분류 헤드 경사가 실패 사진의 손실을 줄이는 방향인지 직접 시험한다.',observed_merit=float(score(best)),probe=probe)
    select_evidence={}
    for s in [331,337,347]:
        select_evidence[s]=compare(s,shortlist,.12,COST,lr)
        note('새 탐색 시드에서 손실 점수와 대안의 실제 업데이트, 검증 결과를 비교했다.',seed=s,outcomes=select_evidence[s])
    best=max(shortlist,key=lambda p:np.median([merit(v[p]) for v in select_evidence.values()]))
    center=float(np.median([merit(v[best]) for v in select_evidence.values()]))
    # Change one factor, preferential exposure, with every other input held fixed.
    rate=.06 if center<=.02 else .20
    note('검증 효과가 작으면 다양성 손실을 줄이고, 양수로 안정되면 개입량을 높여 용량 반응을 확인한다.',selected=best,observed=center,next_rate=rate)
    rates={}
    for s in [349,353,359]:
        base=arm(s,'random',0,COST,lr)
        rates[s]={}
        for f in rng_for(s,1,201).permutation([rate,.12]):
            out=arm(s,best,float(f),COST,lr)
            rates[s][float(f)]=audit_pair(base,out)
        note('같은 시간과 시드에서 배정 비율만 바꾼 효과를 기록했다.',seed=s,outcomes=rates[s])
    rate=max([rate,.12],key=lambda f:np.median([merit(v[f]) for v in rates.values()]))
    # Does actual feature association help when repetition counts are matched?
    ctrl={}
    for s in [367,373]:
        ctrl[s]=compare(s,[best,'gradient_shuffle' if best=='gradient' else 'shuffle'],rate,COST,lr)
        note('고유 타일 수와 반복 횟수를 맞춘 점수 셔플 대조군을 점검했다.',seed=s,outcomes=ctrl[s])
    warm=2
    # Decide whether a later intervention changes the same policy on two new starts.
    timing={}
    for s in [379,383]:
        timing[s]={w:compare(s,[best],rate,180,lr,w)[best] for w in [2,4]}
        note('늦은 전환에서 기준선 대비 이득이 커지는지, 전환별 짝지은 대조로 비교했다.',seed=s,outcomes=timing[s])
    curves={s:json.loads((ART/f'warm-{s}.json').read_text()) for s in timing}
    ready=[w for w in (2,4) if all(curves[s][w-1]['val']['thin_recall']>=.60 for s in curves)]
    if not ready: ready=[max((2,4),key=lambda w:np.median([r[w-1]['val']['thin_recall'] for r in curves.values()]))]
    warm=max(ready,key=lambda w:np.median([merit(v[w]) for v in timing.values()]))
    note('전환 직전 재현율이 이미 무너진 시점을 성숙한 출발점으로 오인하지 않도록 확인했다.',eligible=ready,chosen=warm,warm_recall={s:[r['val']['thin_recall'] for r in v] for s,v in curves.items()})
    lockfile=ART/'lock.json'
    if not lockfile.exists():
        # Preallocate a single fixed set, never peek at test to add seeds.
        observed_warm=[json.loads(p.read_text())[-1]['time']/len(json.loads(p.read_text())) for p in ART.glob('warm-*.json')]
        pair_cost=2*(COST+8)+warm*(float(np.median(observed_warm))+6)
        count=max(8,math.ceil(max(0,TARGET-time.time())/pair_cost))
        lock=dict(policy=best,rate=rate,lr=lr,warm=warm,readiness_min=.60,readiness_extra_max=4,seconds=COST,seeds=[1009+6*k for k in range(count)])
        write(lockfile,lock)
    lock=json.loads(lockfile.read_text());pairs=[]
    note('방법·시간·최종 시드 목록을 잠갔다. 최종 평가 자료를 아직 읽지 않았다.',lock=lock)
    for j,s in enumerate(lock['seeds']):
        actual_warm=lock['warm']
        while True:
            run_warm(s,actual_warm,stable_after=lock['warm'])
            warm_trace=json.loads((ART/f'warm-{s}.json').read_text())
            if warm_trace[actual_warm-1]['val']['thin_recall']>=lock['readiness_min']:break
            if actual_warm>=lock['warm']+lock['readiness_extra_max']:
                actual_warm=max(range(lock['warm'],actual_warm+1),key=lambda i:warm_trace[i-1]['val']['thin_recall'])
                break
            actual_warm+=1
        write(ART/f'readiness-{s}.json',dict(epoch=actual_warm,metric=warm_trace[actual_warm-1]['val']['thin_recall'],trained_warm_epochs=len(warm_trace)))
        order=['random',lock['policy']]
        if j%2:order.reverse()
        r={}
        for pol in order:r[pol]=arm(s,pol,0 if pol=='random' else lock['rate'],lock['seconds'],lock['lr'],actual_warm)
        pairs.append((r['random'],r[lock['policy']]))
        note('확정 비교의 학습·검증이 끝났다. 테스트 성능을 보고 설정을 바꾸지 않는다.',seed=s,training=audit_pair(*pairs[-1]))
    extra=0
    while time.time()<TARGET:
        # Spend remaining allocation on a matched-repeat ablation before opening test.
        seed=lock['seeds'][extra%len(lock['seeds'])]
        arm(seed,'gradient_shuffle' if lock['policy']=='gradient' else 'shuffle',lock['rate'],lock['seconds'],lock['lr'],json.loads((ART/f'readiness-{seed}.json').read_text())['epoch'])
        extra+=1
        if extra>=len(lock['seeds']):break
    summary=evaluate_pair(pairs)
    retained=evaluate_pair(pairs,'retained',True)
    write_report(summary,lock,ctrl)
    with (ROOT/'결과.md').open('a') as f:
        print(f"\n검증 재현율이 가장 높은 체크포인트를 양쪽 모두 보존했을 때 평가 사진의 재현율 차이는 {100*retained['mean_delta'][0]:+.2f}%p, 95% 구간은 {100*retained['ci_low'][0]:+.2f}~{100*retained['ci_high'][0]:+.2f}%p였다. 워밍업 체크포인트도 선택 대상이다.",file=f)
    note('독립 패치 평가를 개봉했다.',mean=summary['mean_delta'],lower=summary['ci_low'],upper=summary['ci_high'])

if __name__=='__main__':main()
