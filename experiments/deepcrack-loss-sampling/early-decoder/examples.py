from pixel_changes import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
names=json.loads((HERE.parent/'manifest.json').read_text())['files']['test']
photos=json.loads((HERE/'pixel-change-summary.json').read_text())['all']['photos']
e=json.loads((HERE/'endpoint.json').read_text())
ds=data('test')
fig,axes=plt.subplots(2,3,figsize=(8,5.2),constrained_layout=True)
for row,key in enumerate(['largest_gains','largest_losses']):
    item=photos[key][0];i=names.index(item['file']);st=i//4*4;at=i-st
    rgb=ds[0][i];thin=ds[2][i].astype(bool);y=np.zeros_like(thin,dtype=int)
    x=batch(ds,np.arange(st,min(st+4,len(names))))[0]
    with torch.inference_mode():
        for seed in SEEDS:
            ts=np.rint(np.array(e['operating_points'][str(seed)]['epoch60'][:2])*2047).astype(int)
            for j,pol in enumerate(['hard','early']):
                m=UNet().to('mps').eval()
                m.load_state_dict(torch.load(HERE/str(seed)/f'{pol}-60.pt',map_location='cpu',weights_only=True))
                with torch.autocast('mps',dtype=torch.float16):z,_=m(x)
                mask=(z[at].float().sigmoid().mul(2047).round()>=ts[j]).cpu().numpy()
                y+= (2*j-1)*(mask&thin).astype(int)
    assert y.sum()/2==item['mean_net_thin_pixels']
    sign=1 if row==0 else -1
    field=uniform_filter(y.astype(float)*sign,size=128,mode='constant')
    cy,cx=np.unravel_index(np.argmax(field[64:-64,64:-64]),field[64:-64,64:-64].shape)
    sl=np.s_[cy:cy+128,cx:cx+128]
    mask=rgb.copy();mask[thin]=[251,215,75]
    changes=rgb.copy();changes[y>0]=[12,215,219];changes[y<0]=[244,73,138]
    for ax,pic in zip(axes[row],[rgb,mask,changes]):ax.imshow(pic[sl],interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
    axes[row,0].set_ylabel(Path(item['file']).stem)
for ax,title in zip(axes[0],['Road surface','Thin crack label','Detection changes']):ax.set_title(title)
fig.savefig(HERE/'pixel-examples.png',dpi=150);plt.close(fig)
