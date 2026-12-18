from pathlib import Path
import sys,hashlib,io,zipfile,json,re
import numpy as np
from PIL import Image
import torch
from scipy import ndimage as nd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
import run as r
from unet_model import SmallUNet
DOMAINS={'Edmonton':'/tmp/edm-active-600.zip','GAPs':'/tmp/gaps-active-384.zip'}
def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=1))
def net(arch,seed):
    model=r.sm.model() if arch=='CNN' else SmallUNet()
    path=ROOT/'weights'/(f'{seed}-mature.pt' if arch=='CNN' else f'unet-{seed}.pt')
    model.load_state_dict(torch.load(path,map_location='cpu'))
    return model.to(r.device).eval()
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class Dataset:
    def __init__(self,name):
        self.name=name
        z=zipfile.ZipFile(DOMAINS[name])
        if name=='GAPs':
            self.z=zipfile.ZipFile(io.BytesIO(z.read('GAPS384/GAPs384_raw_img_gt.zip')))
            self.rgb={Path(k).stem:k for k in self.z.namelist() if k.startswith('img/') and k.endswith('.jpg')}
            self.labels={Path(k).stem.removesuffix('_mask'):k for k in self.z.namelist() if k.startswith('gt/') and k.endswith('_mask.png')}
        else:
            self.z=z
            self.rgb={Path(k).stem:k for k in z.namelist() if '/images/' in k and k.endswith('.png')}
            self.labels={Path(k).stem:k for k in z.namelist() if '/annotations/' in k and k.endswith('.png')}
        self.ids=sorted(self.rgb.keys()&self.labels.keys(),key=lambda k:(re.sub(r'\d','',k),int(re.findall(r'\d+',k)[-1])))
    def image(self,k):return r.image(self.z,self.rgb[k])
    def mask(self,k):
        raw=np.array(Image.open(io.BytesIO(self.z.read(self.labels[k]))).convert('L'))
        assert raw.max() in (0,1,255)
        return raw>0
def windows(x):
    # Four evenly spaced native-scale tiles with their surrounding convolution context.
    h,w=x.shape
    start=lambda n:[round((n-160)*t) for t in (.22,.78)]
    assert min(h,w)>=320
    return np.stack([x[y:y+160,c:c+160] for y in start(h) for c in start(w)])
def logits(model,views):
    with torch.no_grad():
        return np.concatenate([model(r.tensor(a)/255)[:,0,12:-12,12:-12].cpu().numpy() for a in np.array_split(views,int(np.ceil(len(views)/32)))])
def manifest_split(ids):
    rng=np.random.default_rng(52107);blocks=[]
    for prefix in sorted(set(re.sub(r'\d','',k) for k in ids)):
        family=[k for k in ids if re.sub(r'\d','',k)==prefix]
        blocks.extend([family[i:i+10] for i in range(0,len(family),10) if len(family[i:i+10])>=4])
    order=rng.permutation(len(blocks)); assert len(order)>=32
    def sample(block):return sorted(rng.choice(blocks[block],4,replace=False).tolist())
    panels=[[k for b in order[i:i+5] for k in sample(b)] for i in (0,5,10,15)]
    query=[(k,int(b)) for b in order[20:32] for k in sample(b)]
    return panels,query
def thin(m):
    d=nd.distance_transform_edt(m)
    return m & (d<=1.5) & (d==nd.maximum_filter(d,size=3))
