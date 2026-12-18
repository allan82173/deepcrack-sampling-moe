from pathlib import Path
from base64 import b64encode
import numpy as np
import json
D=Path(__file__).resolve().parent
load=lambda name:json.loads((D/name).read_text())
r=load('results.json')
stats=r['rows']
def raw(name,typ,part='train'):
    ext='jpg' if typ=='img' else 'png'
    content=(D/'raw'/f'{part}_{typ}'/(name+'.'+ext)).read_bytes()
    return 'data:image/'+('jpeg' if ext=='jpg' else 'png')+';base64,'+b64encode(content).decode()
def mask(name,tag):
    a=np.load(D/'raw'/f'{tag}-{name}.npy')
    return b64encode(np.packbits(a).tobytes()).decode()
samples={name:[raw(name,'img','test'),raw(name,'lab','test'),mask(name,'e1'),mask(name,'C')] for name in ['11231-4','11231-3','11301-2']}
names={'unet':'기본 U-Net','unet4':'가중 U-Net ×4','m4u':'발표 MoE ×4 균등','m6s':'발표 MoE ×6 집중','e1':'1차 ×6 균등','e4':'4차 인코더 확장','e5':'5차 B 추가 신호','A':'6A 명암 경로','B':'6B 픽셀 쌍','C':'6C 방향 확장'}
def cells(vals):return ''.join('<td>'+str(v)+'</td>' for v in vals)
def row(label,vals,focus=False):
    return '<tr'+(' class="hi"' if focus else '')+'><td>'+label+'</td>'+cells(vals)+'</tr>'
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in headers.split('|'))+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
def fmt(x):return f'{x:+.2f}'.replace('-','−')
def band(key,i):
    a=r['contrasts']['C-'+key]
    return fmt(a['delta'][i])+'　['+' , '.join(map(fmt,a['photo95'][i]))+']'
tab_delta=table('6C와 비교할 모델|가는 균열 차이 [95% 구간]|굵은 균열 차이 [95% 구간]',[row(names[k],[band(k,0),band(k,1)],k=='e1') for k in ['unet','unet4','m6s','e1','e4','e5']])
tab_fixed=table('모델|오탐률 %|가는 %|굵은 %|중심선 %|IoU %',[row(names[k],[f"{stats[k]['fixed_fpr_pct']:.3f}",*[f'{a:.2f}' for a in stats[k]['fixed_recall']],f"{stats[k]['iou']:.2f}"],k in ('e1','C')) for k in names])
par=load('params/summary.json')
tab_drift=table('구간|파라미터 수|1차 이동 L2|1차↔5차 L2|상대 거리',[row(k,[f"{v['n']:,}",f"{v['delta1_l2']:.3f}",f"{v['drift_l2']:.3f}",f"{v['drift_over_e1_move']:.3f}"]) for k,v in par['stages'].items()])
e=load('e1_probe.json')
layer_names={'skip0':'256 스킵 연결','skip1':'128 스킵 연결','skip2':'64 스킵 연결','skip3':'32 스킵 연결','bridge':'16 병목','dec0':'32 공유 디코더','dec1':'64 공유 디코더','A2':'128 전문가 A','B2':'128 전문가 B','A3':'256 전문가 A','B3':'256 전문가 B'}
tab_pert=table('평균 처리한 구간|가는 %p|굵은 %p|중심선 %p',[row(n,[fmt(b-a) for a,b in zip(e['full']['recall'],e[k]['recall'])],k in ('B2','skip1')) for k,n in layer_names.items()])
depth=load('depth.json')
d_names={'edge':'2px 이내','mid':'2px 초과~8px','deep':'8px 초과','two':'두 사진 · 전체 굵은 부분','two_deep':'두 사진 · 8px 초과','others':'나머지 235장 · 전체 굵은 부분'}
tab_depth=table('가장 가까운 배경까지 거리|픽셀 수|1차 %|6C %|검출 픽셀 순변화',[row(n,[f"{depth['counts'][k]:,}",f"{depth['e1']['recall'][k]:.2f}",f"{depth['C']['recall'][k]:.2f}",f"{depth['delta_pixels'][k]:+,.0f}"],k in ('deep','two')) for k,n in d_names.items()])
train_examples=''.join('<figure><div class="pair"><img alt="원본" src="'+raw(k,'img')+'"><img alt="수작업 정답" src="'+raw(k,'lab')+'"></div><figcaption><b>'+k+'</b>　'+ex+'</figcaption></figure>' for k,ex in [('11139','원본 균열 픽셀 12,885개 중 15개만 가는 부분이다. 동일한 15개가 겹치는 네 타일에 들어갔고 모두 59회 내내 추가 대상이었다.'),('7Q3A9064-20','굵고 흐릿한 균열이다. 5차에서 평균 추가 가중치가 가장 높았던 좌상단 타일의 가는 부분은 28픽셀, 균열의 0.63%였다.'),('11122-3','가는 두 줄이 갈라져 보인다. 타일 133과 134의 가는 픽셀은 각각 792개와 883개였고 5차 보너스 대상으로 한 번도 선택되지 않았다.')])
template=(D/'report.template').read_text()
for key,val in dict(CHART=(D/'chart.fragment').read_text(),DELTA=tab_delta,FIXED=tab_fixed,DRIFT=tab_drift,LAYERS=tab_pert,DEPTH=tab_depth,EXAMPLES=train_examples,SAMPLES=json.dumps(samples)).items():
    template=template.replace('@@'+key+'@@',val)
(D/'DeepCrack_6차_연구보고서.html').write_text(template)
