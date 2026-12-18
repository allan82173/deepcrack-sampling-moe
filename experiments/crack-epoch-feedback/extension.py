"""Pre-specified independent follow-up on road images after the primary study."""
import hashlib
import io
import zipfile
from PIL import Image
from scipy.io import loadmat
from scipy import ndimage as nd
from core import *
from branch import run
from evaluate import ZERO,RES
from evaluate_locked import evaluate_pair

def tile_rows():
    # Include every complete image using non-overlapping crops. Pad only model inputs.
    zpath=CACHE/'cfd.zip'
    assert hashlib.sha256(zpath.read_bytes()).hexdigest()=='f0426d780b4abe72ab04adef26a0d6a66d292ca09ae9bd8b7b026b6609380b9c'
    with zipfile.ZipFile(zpath) as z:
        rows=[]
        for mat in sorted(p for p in z.namelist() if '/groundTruth/' in p and p.endswith('.mat')):
            target=loadmat(io.BytesIO(z.read(mat)),simplify_cells=True)['groundTruth']['Segmentation']
            # Same binary-annotation eligibility rule as the previous CFD study.
            if set(np.unique(target))!={1,2}: continue
            image=np.array(Image.open(io.BytesIO(z.read(mat.replace('/groundTruth/','/image/').replace('.mat','.jpg')))).convert('RGB'))
            mask=target==2
            assert mask.shape==image.shape[:2]
            h,w=mask.shape;tiles=[]
            for y in range(0,h,256):
                for x in range(0,w,256):
                    img=image[y:y+256,x:x+256]
                    m=mask[y:y+256,x:x+256]
                    rgb=np.pad(img,((0,256-len(m)),(0,256-m.shape[1]),(0,0)),mode='reflect')
                    r=nd.distance_transform_edt(m)
                    ridge=m&(r==nd.maximum_filter(r,size=3))
                    width=float(2*r[ridge].mean()) if m.any() else float('inf')
                    tiles.append((rgb,m,width))
            rows.append((Path(mat).stem,tiles))
    return rows

@torch.inference_mode()
def external(result,rows,cut):
    m,_=create(result['seed']);m.load_state_dict(torch.load(result['checkpoint'],map_location='cpu',weights_only=True));m.eval()
    mean=torch.tensor([.485,.456,.406],device='mps')[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device='mps')[None,:,None,None]
    counts=[]
    for name,tiles in rows:
        inp=torch.from_numpy(np.stack([item[0] for item in tiles])).to('mps').permute(0,3,1,2)/255
        raw=logits(m,(inp-mean)/sd).cpu().numpy()
        scores=np.clip(np.rint(raw*RES)+ZERO,0,16383)
        row=np.zeros(6,dtype=np.int64)
        for pred,(_,mask,width) in zip(scores>result['threshold'],tiles):
            pred=pred[:mask.shape[0],:mask.shape[1]]
            tp=int((pred&mask).sum());pcount=int(mask.sum())
            row+=[tp,int((pred&~mask).sum()),pcount,mask.size-pcount,tp if width<=cut else 0,pcount if width<=cut else 0]
        counts.append(row)
    return np.stack(counts)

def follow():
    lock=json.loads((ART/'lock.json').read_text())
    primary=json.loads((ART/'confirmation-test.json').read_text())
    delta=primary['mean_delta'];ci=primary['ci_low']
    success=delta[0]>=.02 and ci[0]>0 and delta[1]>=-.005 and delta[2]<=.0025
    # Even a primary win needs a matched-repeat check for attribution.
    d,_,_,_,cut=parts();del d
    rows=[] if success else tile_rows();chosen=lock['seeds'][:5]
    print('secondary starts',len(rows),'independent road images',flush=True)
    all_counts=[];matched=[]
    for j,s in enumerate(chosen):
        actual_warm=json.loads((ART/f'readiness-{s}.json').read_text())['epoch']
        def label(pol,rate):
            return f"s{s}-w{actual_warm}-{pol}-p{round(100*rate):02d}-t{lock['seconds']}-lr{round(lock['lr']*100)}"
        base=label('random',0);active=label(lock['policy'],lock['rate']);shuffle='gradient_shuffle' if lock['policy']=='gradient' else 'shuffle';control=label(shuffle,lock['rate'])
        # Same repeated tile count per complete epoch. Wall time is matched.
        run(s,actual_warm,shuffle,lock['rate'],lock['seconds'],control,lock['lr'])
        matched.append((control,active))
        if success:continue
        arms=[external(json.loads((ART/key/'result.json').read_text()),rows,cut) for key in [base,control,active]]
        all_counts.append(arms)
        np.savez_compressed(ART/'external-road-counts.npz',counts=all_counts,ids=[row[0] for row in rows])
    matched_result=evaluate_pair(matched,'secondary-score-vs-shuffle')
    if success:
        with (ROOT/'결과.md').open('a') as f:
            print(f"\n고유 타일 수·반복 분포를 에포크별로 맞춘 셔플 대조군 대비 재현율 차이는 {100*matched_result['mean_delta'][0]:+.2f}%p (5시드)였다. 세부 구간과 원본별 카운트는 보조 실험 파일에 보관했다.",file=f)
        print('matched repeat ablation complete',flush=True)
        return
    counts=np.array(all_counts)
    def values(v):
        t,f,p,b,u,n=np.moveaxis(v,-1,0)
        return np.stack([u/np.maximum(n,1),t/np.maximum(p+f,1),f/np.maximum(b,1)],axis=-1)
    raw=values(counts.sum(2)).mean(0)
    rng=np.random.default_rng(811)
    boot=[]
    for _ in range(5000):
        ii=rng.integers(len(chosen),size=len(chosen));jj=rng.integers(len(rows),size=len(rows))
        if counts[0,0,jj,5].sum()==0:continue
        a=values(counts[ii][:,:,jj].sum(2)).mean(0);boot.append(a[2]-a[0])
    bounds=np.quantile(boot,[.025,.975],axis=0).tolist() if boot else None
    summary=dict(n=len(rows),n_thin=int((counts[0,0,:,5]>0).sum()),seeds=chosen,
                 metrics=['thin_recall','iou','fpr'],arms=['random','shuffle','adaptive'],
                 absolute=raw.tolist(),delta=(raw[2]-raw[0]).tolist(),ci=bounds,match_delta=matched_result['mean_delta'])
    write(ART/'external-road.json',summary)
    with (ROOT/'결과.md').open('a') as f:
        print('\n## 6시간 이후 추가 검증\n',file=f)
        print(f"같은 S2DS 평가 사진에서 선택 점수만 섞은 대조군 대비 가는 균열 재현율 차이는 {100*matched_result['mean_delta'][0]:+.2f}%p였다(5시드, 별도 보조 비교).",file=f)
        if bounds:
            print(f"독립 도로 사진 CFD {len(rows)}장의 고정 모델 전이 평가에서는 가는 타일이 포함된 사진이 {summary['n_thin']}장이었다. S2DS 임계값을 그대로 적용한 가는 균열 재현율 차이는 {100*summary['delta'][0]:+.2f}%p, 95% 구간 {100*bounds[0][0]:+.2f}~{100*bounds[1][0]:+.2f}%p였다. 실제 배경 오탐률 차이는 {100*summary['delta'][2]:+.2f}%p다. 서로 다른 데이터의 실제 오탐 수준과 균열 폭 분포가 달라 지표를 합치지 않았다.",file=f)
        else: print('S2DS 기준 폭을 충족하는 CFD 평가 균열이 없어 외부 미세균열 재현율을 판정할 수 없었다.',file=f)
        print('\n[외부 데이터 원시 카운트](runs/external-road-counts.npz)',file=f)
    print(summary,flush=True)

if __name__=='__main__':
    while not (ROOT/'결과.md').exists():time.sleep(45)
    follow()
