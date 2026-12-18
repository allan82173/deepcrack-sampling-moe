"""Select the closest pair in post-blur contrast across opposing filter decisions."""
import numpy as np
from PIL import Image, ImageDraw
from study import prepare, root
rows=prepare(False)['train']
s=np.array([r[3] for r in rows]); t=np.array([r[4] for r in rows])
ok=np.flatnonzero(np.isfinite(s))
ids=ok[np.random.default_rng(2026).permutation(len(ok))[:len(ok)//2]]
k=len(ids)//3
def rejected(values):
    return set(ids[np.argsort(values[ids],kind='stable')[:k]].tolist())
absolute=rejected(t); relative=rejected(t/(s+1))
a,b=min(((i,j) for i in absolute-relative for j in relative-absolute),key=lambda pair:abs(t[pair[0]]-t[pair[1]]))
canvas=Image.new('RGB',(615,468),'white');draw=ImageDraw.Draw(canvas)
for x,title in enumerate(['Original','Blurred training view','Annotation']):
    draw.text((10+202*x,4),title,fill='black')
for y,idx in enumerate([a,b]):
    arr,blur,mask,orig,post,sigma,_,group=rows[idx]
    top=23+y*221
    for x,image in enumerate([arr,blur,np.uint8(mask)*255]):
        canvas.paste(Image.fromarray(image).resize((192,192),Image.Resampling.NEAREST),(10+202*x,top))
    draw.text((10,top+194),f'{group}   |   contrast {orig:.1f} -> {post:.1f}   |   sigma {sigma}   |   revert: '+('absolute' if y==0 else 'relative'),fill='black')
canvas.save(root/'filter-examples.png')
print('absolute and relative overlap:',len(absolute & relative),'of',k,'; examples:',[(i,rows[i][7],round(s[i],2),round(t[i],2)) for i in (a,b)])
