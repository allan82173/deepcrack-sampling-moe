"""Make a fixed DeepCrack manifest; run with the local Python that has scikit-image."""
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from skimage.morphology import skeletonize

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'reproduction/cache'
SHA='ec3fc2bee3b71c2cc3c74739cbc51c97b77f78193d08ce3dda0e16d7d41bf585'


def read_pair(z,name):
    def get(path,mode):
        return np.asarray(Image.open(io.BytesIO(z.read(path))).convert(mode))
    x=get(name,'RGB')
    y=get(name.replace('_img/','_lab/').replace('.jpg','.png'),'L')>127
    if y.shape[0]>y.shape[1]:
        x,y=np.rot90(x),np.rot90(y)
    sk=skeletonize(np.ascontiguousarray(y));thin=np.zeros_like(y)
    if sk.any():
        radius=nd.distance_transform_edt(y)
        nn=nd.distance_transform_edt(~sk,return_distances=False,return_indices=True)
        thin=y & ((2*radius[tuple(nn)]-1)<=3)
    return x,y,thin


def prepare():
    CACHE.mkdir(parents=True,exist_ok=True)
    import sys
    f=Path(sys.argv[1])
    assert hashlib.sha256(f.read_bytes()).hexdigest()==SHA
    with zipfile.ZipFile(f) as z:
        files=lambda part:sorted(n for n in z.namelist() if n.startswith(part+'_img/') and n.endswith('.jpg'))
        dev=files('train'); perm=np.random.default_rng(20261128).permutation(len(dev))
        parts={'train':[dev[i] for i in sorted(perm[30:])],'val':[dev[i] for i in sorted(perm[:30])],'test':files('test')}
        assert list(map(len,parts.values()))==[270,30,237]
        coords=[(y,x) for y in (0,128) for x in (0,96,192,288)]
        rows=[]
        for part,names in parts.items():
            nt=len(names)*(8 if part=='train' else 1)
            shape=(256,256) if part=='train' else (384,544)
            mmap=lambda key,tail:np.lib.format.open_memmap(CACHE/f'{part}-{key}.npy',mode='w+',dtype='u1',shape=(nt,*shape,*tail))
            rgb,mask,thin=mmap('x',(3,)),mmap('y',()),mmap('thin',())
            k=0
            for name in names:
                x,y,t=read_pair(z,name)
                for i,j in coords if part=='train' else [(0,0)]:
                    sl=np.s_[i:i+shape[0],j:j+shape[1]]
                    img,m=x[sl],y[sl];rgb[k],mask[k],thin[k]=img,m,t[sl]
                    if part=='train':
                        gray=img.astype('float32').mean(2)
                        ring=nd.binary_dilation(m,iterations=3)&~m
                        rows.append([m.mean(),t[sl].sum()/max(m.sum(),1),abs(gray[m].mean()-gray[ring].mean()) if m.any() and ring.any() else 0,
                                     nd.laplace(gray).var(),(m^nd.binary_erosion(m)).sum()/max(m.sum(),1)])
                    k+=1
            for a in (rgb,mask,thin):a.flush()
        np.save(CACHE/'features.npy',np.asarray(rows,dtype=np.float32))
        prefix=lambda n:re.sub(r'-\d+$','',Path(n).stem)
        overlap=set(map(prefix,parts['train'])) & set(map(prefix,parts['test']))
        manifest=dict(files=parts,zip_sha256=SHA,train_coordinates=coords,test_prefix_overlap=[n for n in parts['test'] if prefix(n) in overlap])
        # Keep the reference split verifiable without shipping a dataset manifest.
        split_bytes = json.dumps(parts, sort_keys=True, separators=(',', ':')).encode()
        if hashlib.sha256(split_bytes).hexdigest() != 'a8fceba8044c5aa0062e4818505bbcc770ebdcd26535512fa64ffb873bf51615':
            raise ValueError('Unexpected DeepCrack split')
        path = ROOT.parents[1] / 'deepcrack-bottleneck' / 'manifest.json'
        if path.exists():
            if json.loads(path.read_text())['files'] != parts:
                raise ValueError('Existing manifest uses a different split')
        else:
            path.write_text(json.dumps(manifest, indent=1))
        print('ready',len(rows),'training tiles;',len(manifest['test_prefix_overlap']),'test photos with shared filename prefix')


if __name__=='__main__':
    prepare()
    for part in ['val','test']:
        y=np.load(CACHE/f'{part}-y.npy').astype(bool)
        thin=np.load(CACHE/f'{part}-thin.npy').astype(bool)
        centre=np.stack([skeletonize(a) for a in y]) & thin
        near=np.stack([nd.binary_dilation(a,iterations=2)&~a for a in y])
        np.save(CACHE/f'{part}-centre.npy',centre.astype('u1'))
        np.save(CACHE/f'{part}-near.npy',near.astype('u1'))
    (CACHE/'ready.txt').write_text(SHA)
