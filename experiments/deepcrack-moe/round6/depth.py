"""Post-lock only. Partition the same model decisions by distance to mask background."""
import json
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from common import v,R,E1,top,details
from model import CrackMoE
torch.set_num_threads(2)
names=json.loads((R.parents[1]/'deepcrack-bottleneck/manifest.json').read_text())['files']['test']
y,t=v.load('test',('y','thin'))
k=y>t
z=np.stack([distance_transform_edt(a) for a in y])
hard=np.array([n in ('test_img/11231-3.jpg','test_img/11231-4.jpg') for n in names])[:,None,None]
sets={key:k&(z>l)&(z<=u) for key,l,u in [('edge',0,2),('mid',2,8),('deep',8,1000)]}
sets.update({'two':k&hard,'two_deep':k&hard&(z>8),'others_deep':k&~hard&(z>8),'others':k&~hard})
result={'counts':{key:int(a.sum()) for key,a in sets.items()}}
for tag,cls,path in [('e1',v.HighResMoEUNet,E1),('C',CrackMoE,R/'1201-six-C')]:
    model=cls().to('mps')
    model.load_state_dict(torch.load(path/'final.pt',map_location='mps',weights_only=True))
    q=details(model, 'test')
    saved=np.load(path/'test.npz')['test']
    for i in range(len(y)):
        for j,mask in enumerate((y[i]==0,y[i]>0,t[i]>0)):
            assert np.array_equal(np.bincount(q[i][mask],minlength=2048),saved[i,j]),(tag,i,j)
    bg=top(saved[:,0].sum(0))
    cut=int((bg>bg[0]*.006).sum())
    w=float((.006*bg[0]-bg[cut])/(bg[cut-1]-bg[cut]))
    vals={}
    for name,mask in sets.items():
        a=q[mask]
        vals[name]=float((np.count_nonzero(a>=cut)+w*np.count_nonzero(a==cut-1)))
    result[tag]=dict(cut=cut,hit=vals,recall={key:100*v0/result['counts'][key] for key,v0 in vals.items()})
    for n in ['11231-4','11231-3','11301-2']:
        i=names.index('test_img/'+n+'.jpg')
        np.save(R/'raw'/(tag+'-'+n+'.npy'),q[i]>=cut)
for key in sets:
    result.setdefault('delta_pixels',{})[key]=result['C']['hit'][key]-result['e1']['hit'][key]
print(result)
v.dump(R/'depth.json',result)
