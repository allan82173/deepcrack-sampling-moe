"""CPU audit of DeepCrack development masks and E5 training policies. No reserved images or predictions."""
import csv, hashlib, io, json, re, zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.stats import spearmanr
from skimage.morphology import skeletonize

OUT = Path(__file__).resolve().parent
MOE = OUT.parents[1]
BASE = Path.home() / '.cache/deepcrack-study'
MANIFEST = json.loads((MOE.parent / 'deepcrack-bottleneck/manifest.json').read_text())
COORDS = MANIFEST['train_coordinates']
policies = []
for ep in range(2, 61):
    with np.load(MOE / f'expert_b/policy-{ep:02d}.npz') as policy:
        policies.append(policy['bonus'].astype(float))
bonus = np.stack(policies)
assert bonus.shape == (59,2160)
hits, mass = (bonus>0).sum(0), bonus.sum(0)
mask_values, dimensions = Counter(), Counter()
per_photo, per_tile = [], []
cover = np.zeros((384,544),dtype=np.int16)
for y,x in COORDS:
    cover[y:y+256,x:x+256] += 1
assert cover.min() == 1
prefix = lambda name: re.sub(r'-\d+$', '', Path(name).stem)
cache = BASE/'cache'

def read(z,n,mode):
    assert n.startswith(('train_img/','train_lab/'))
    raw=z.read(n)
    with Image.open(io.BytesIO(raw)) as image:
        return np.array(image.convert(mode)), hashlib.sha256(raw).hexdigest()

def pct(a,b):
    return 100.*float(a)/float(b) if b else 0.

def save_csv(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

with zipfile.ZipFile(BASE/'DeepCrack.zip') as z:
    for part in ('train','val'):
        X,Y,T=[np.load(cache / f'{part}-{k}.npy', mmap_mode='r') for k in ('x','y','thin')]
        for idx,name in enumerate(MANIFEST['files'][part]):
            img,ih=read(z,name,'RGB')
            mask_name=name.replace('_img/', '_lab/').replace('.jpg','.png')
            mask,mh=read(z,mask_name,'L')
            dimensions[str(mask.shape)]+=1
            mvals,mc=np.unique(mask,return_counts=True)
            mask_values.update(dict(zip(map(int,mvals),map(int,mc))))
            assert img.shape[:2]==mask.shape
            rotated=mask.shape[0]>mask.shape[1]
            if rotated:
                img,mask=np.rot90(img),np.rot90(mask)
            assert img.shape==(384,544,3)
            fg=mask>127
            sk=skeletonize(np.ascontiguousarray(fg))
            widths=2*nd.distance_transform_edt(fg)-1
            nn=nd.distance_transform_edt(~sk,return_distances=False,return_indices=True)
            thin=fg & (widths[tuple(nn)]<=3)
            thick=fg & ~thin
            touching=thin & nd.maximum_filter(thick,size=7,mode='constant')
            away=thin & ~touching
            edge=fg & ~nd.binary_erosion(fg)
            comp,n=nd.label(thin,np.ones((3,3)))
            sizes=np.bincount(comp.ravel())[1:]
            gray=img.astype(float).mean(2)
            local_counts=nd.uniform_filter((~fg).astype(float),size=7,mode='constant')
            local_means=nd.uniform_filter(gray*(~fg),size=7,mode='constant')/np.maximum(local_counts,1e-9)
            valid=thin&(local_counts>1e-4)
            contrast=np.abs(local_means-gray)
            cov=cover if part=='train' else np.ones_like(cover)
            rec=dict(split=part,index=idx,name=name,label=mask_name,prefix=prefix(name),
                     rotated=rotated,img_sha256=ih,label_sha256=mh,pixels=fg.size,
                     crack=int(fg.sum()),thin=int(thin.sum()),thick=int(thick.sum()),
                     near_thick=int(touching.sum()),away=int(away.sum()),edge=int(edge.sum()),
                     thin_edge=int((thin&edge).sum()),sk_thin=int((thin&sk).sum()),sk_total=int(sk.sum()),
                     thin_components=int(n),component_area_le16=int(sizes[sizes<=16].sum()),
                     valid_contrast=int(valid.sum()),abs_contrast_sum=float(contrast[valid].sum()),
                     thin_lt15=int((valid&(contrast<15)).sum()),
                     crop_thin=int(cov[thin].sum()),crop_fg=int(cov[fg].sum()),
                     crop_mult_ge4_thin=int((thin & (cov>=4)).sum()))
            per_photo.append(rec)
            for k,(y,x) in enumerate(COORDS if part=='train' else [(0,0)]):
                i=idx*8+k if part=='train' else idx
                sl=(slice(y,y+256),slice(x,x+256)) if part=='train' else (slice(None),slice(None))
                assert np.array_equal(X[i],img[sl]) and np.array_equal(Y[i],fg[sl]) and np.array_equal(T[i],thin[sl]),(part,i,name)
                if part!='train': continue
                m,t=fg[sl],thin[sl]
                yy,xx=np.nonzero(t)
                r=nd.maximum_filter(t,size=7,mode='constant')
                a,b,c=int(m.sum()),int(t.sum()),int(r.sum())
                u=int(touching[sl].sum())
                support=(yy+y).astype('<i4')*544+(xx+x)
                valid_ij=valid[sl]
                per_tile.append(dict(id=i,name=name,y0=y,x0=x,crack=a,thin=b,near_thick=u,away=b-u,
                      support_key=name+'#'+hashlib.sha256(support.tobytes()).hexdigest() if b else '',
                      thin_bbox_xyxy=' '.join(map(str,(xx.min()+x, yy.min()+y,xx.max()+x,yy.max()+y))) if b else '',
                      thin_pct_fg=pct(b,a),near_pct_thin=pct(u,b),
                      thin_contrast=float(contrast[sl][valid_ij].mean()) if valid_ij.any() else 0.,
                      edge_pct_fg=pct(edge[sl].sum(),a),ring=c,ring_thick=int((thick[sl]&r).sum()),
                      ring_background=int((~m&r).sum()),ring_pct=pct(c,t.size),
                      ring_bce_coeff_pct=pct(c*6,t.size+c*5),
                      e5_hits=int(hits[i]),e5_bonus=float(mass[i])))
assert len(per_tile)==2160 and len(per_photo)==300
groups=Counter(r['support_key'] for r in per_tile if r['thin'])
for r in per_tile:
    r['same_support_crops']=groups[r['support_key']]
save_csv('photos.csv',per_photo)
save_csv('tiles.csv',per_tile)

def column(rows,key):
    return np.array([r[key] for r in rows])

def part_summary(part):
    tab=[r for r in per_photo if r['split']==part]
    sums={k:int(column(tab,k).sum()) for k in ('pixels','crack','thin','thick','near_thick','away','edge','thin_edge','sk_thin','sk_total','thin_components','component_area_le16','valid_contrast','thin_lt15','crop_thin','crop_fg','crop_mult_ge4_thin')}
    q=sums
    return dict(photos=len(tab),empty=int((column(tab,'crack')==0).sum()),
                no_thin=int((column(tab,'thin')==0).sum()),groups_by_prefix=len(set(column(tab,'prefix'))),
                unique_image_files=len(set(column(tab,'img_sha256'))),
                crack_area_pct=pct(q['crack'],q['pixels']),thin_pct_fg=pct(q['thin'],q['crack']),
                thin_near_thick_pct=pct(q['near_thick'],q['thin']),thin_edge_pct=pct(q['thin_edge'],q['thin']),
                thick_edge_pct=pct(q['edge']-q['thin_edge'],q['thick']),thin_component_le16_pct=pct(q['component_area_le16'],q['thin']),
                thin_copies=q['crop_thin']/q['thin'],coverage_ge4_pct_thin=pct(q['crop_mult_ge4_thin'],q['thin']),
                mean_abs_contrast=column(tab,'abs_contrast_sum').sum()/q['valid_contrast'],counts=sums)

a={k:column(per_tile,k) for k in per_tile[0]}
eligible=a['thin']>0
assert not mass[~eligible].any()
def cum(indices):
    return dict(n=int(indices.sum()),eligible_pct=pct(indices.sum(),eligible.sum()),bonus_pct=pct(mass[indices].sum(),mass.sum()),
                n_photos=len(set(a['name'][indices])))

def describe(indices):
    med={k:float(np.median(a[k][indices])) for k in ('thin','crack','thin_pct_fg','near_pct_thin','thin_contrast','edge_pct_fg','ring_pct','ring_bce_coeff_pct')}
    return dict(**cum(indices),median=med,thin_pct_fg_pooled=pct(a['thin'][indices].sum(),a['crack'][indices].sum()),
            near_thick_pct_thin_pooled=pct(a['near_thick'][indices].sum(),a['thin'][indices].sum()),
            ring_pct_thick=pct(a['ring_thick'][indices].sum(),a['ring'][indices].sum()),
            ring_pct_background=pct(a['ring_background'][indices].sum(),a['ring'][indices].sum()),
            same_support_repeated=int((a['same_support_crops'][indices]>=2).sum()))

strata={'eligible':eligible,'always':hits==59,'never_eligible':eligible&(hits==0),
        'top_decile':mass>=np.quantile(mass[eligible],.9),
        'all_thin_near_thick':eligible&(a['away']==0),
        'majority_near_thick':eligible&(a['near_pct_thin']>=50),
        'thin_le_64':eligible&(a['thin']<=64),
        'thin_lt10pct_of_crack':eligible&(a['thin_pct_fg']<10),
        'thin_ge50pct_of_crack':eligible&(a['thin_pct_fg']>=50),
        'support_repeated':a['same_support_crops']>=2}
tb=mass.reshape(-1,8).sum(1)
val=[r for r in per_photo if r['split']=='val']
tr=[r for r in per_photo if r['split']=='train']
prefix_train=set(column(tr,'prefix'))
weighted={key:float(np.average(a[key],weights=mass)) for key in ('thin','crack','thin_pct_fg','near_pct_thin','ring_pct','ring_bce_coeff_pct')}
w=mass@a['ring']
bce_total=(mass.sum()*65536+5*w)
coeff_parts=dict(inside_ring=pct(6*w,bce_total),inside_thin=pct(6*(mass@a['thin']),bce_total),
                inside_ring_thick=pct(6*(mass@a['ring_thick']),bce_total),
                outside_ring=pct(mass.sum()*65536-w,bce_total))
summary=dict(protocol='Train and validation only. Raw RGB and binary masks reconstructed and checked against every cached crop and full validation image. Counts and weights, not gradients.',
             raw_mask_values=dict(mask_values),raw_dimensions=dict(dimensions),
             train=part_summary('train'),val=part_summary('val'),val_same_prefix_as_train=sum(r['prefix'] in prefix_train for r in val),
             image_hash_train_val_overlap=len(set(column(val,'img_sha256'))&set(column(tr,'img_sha256'))),
             coverage_multiplicity={str(k):int((cover==k).sum()) for k in np.unique(cover)},
             mean_pixel_copies=cover.mean(),n_distinct_thin_supports=len(groups),
             weighted_average_per_tile=weighted,bonus_bce_coefficient_pct=coeff_parts,
             groups={k:describe(v) for k,v in strata.items()},
             rho_vs_bonus_eligible={k:float(spearmanr(a[k][eligible],mass[eligible]).statistic) for k in weighted},
             max_bonus_tile_ids=np.argsort(-mass)[:10].tolist(),
             top_10_pct_photos_share_pct=pct(np.sort(tb)[-27:].sum(),tb.sum()),
             top_photo_names=[tr[i]['name'] for i in np.argsort(-tb)[:8]])
(OUT/'audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
for k in ('train','val','bonus_bce_coefficient_pct','rho_vs_bonus_eligible','val_same_prefix_as_train','image_hash_train_val_overlap','top_10_pct_photos_share_pct'):print(k,summary[k])
for k,s in summary['groups'].items():print(k,s['n'],round(s['bonus_pct'],2),round(s['median']['near_pct_thin'],2),round(s['median']['thin_pct_fg'],2),round(s['median']['thin_contrast'],2))
