"""A fixed support example; visual check only, excluded from query."""
import json
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
from evaluate import ROOT,aigle,thin
pools,_,_=aigle()
x,m,name=pools[0][0]
# First panel, first support image. Show a 120px window with the most mask pixels.
s=120;y,c=np.unravel_index(np.argmax(nd.uniform_filter(m.astype('f'),size=s)),m.shape)
y=np.clip(y-s//2,0,m.shape[0]-s);c=np.clip(c-s//2,0,m.shape[1]-s)
sl=np.s_[y:y+s,c:c+s]; edited=nd.binary_dilation(m)
indices=nd.distance_transform_edt(edited,return_distances=False,return_indices=True)
cf=x[tuple(indices)]
def rgb(a): return np.repeat(a[:,:,None],3,axis=2)
overlay=rgb(x); overlay[thin(m)]=[255,110,0]
ims=[rgb(x)[sl],overlay[sl],rgb(cf)[sl]]
canvas=Image.new('RGB',(s*3+6,s),'white')
for i,a in enumerate(ims):
    canvas.paste(Image.fromarray(a),(i*(s+3),0))
canvas.resize((732,240),Image.Resampling.NEAREST).save(ROOT/'support-example.png')
print(name,int(m[sl].sum()))
