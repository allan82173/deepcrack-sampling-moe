"""Equal-mass control for tile reweighting, same 12 train batches as probe.py."""
import json
import torch
import numpy as np
from probe import batches,paths,HighResMoEUNet,DIR,dilate3,thin_ring_loss,nn

def summarize(tag):
    m=HighResMoEUNet()
    m.load_state_dict(torch.load(paths[tag],weights_only=True,map_location='cpu'))
    m.train().requires_grad_(False)
    for layer in m.modules():
        if isinstance(layer,nn.BatchNorm2d):layer.track_running_stats=False
    m.to(memory_format=torch.channels_last)
    totals={name:{} for name in ('bonus','uniform_same_sum','selected_same_sum')}
    for i,x,y,t,q in batches():
        with torch.no_grad():
            _,_,zb,_,_=m(x,True)
            r=dilate3(t)
        zb=zb.detach().requires_grad_()
        tile=thin_ring_loss(zb,y,1+5*r)
        (dz,)=torch.autograd.grad(.15*tile.mean(),zb)
        masks={'thin':t,'near_thick':r*y*(1.-t),'other_thick':(1.-r)*y,
               'near_bg':r*(1.-y),'far_bg':(1.-r)*(1.-y)}
        assert torch.equal(sum(masks.values()),torch.ones_like(y))
        for name,weights in [('bonus',q),('uniform_same_sum',torch.ones_like(q)*q.mean()),
                            ('selected_same_sum',(q>0).float()*q.sum()/(q>0).sum())]:
            row=totals[name]
            for region,mask in masks.items():
                row[region]=row.get(region,0.)+float((weights[:,None,None]*mask*dz.abs()).sum())
    for k,row in totals.items():
        total=sum(row.values())
        row['regions_pct']={region:val/total*100 for region,val in row.items()}
        row['off_ring_pct']=100*(row['other_thick']+row['far_bg'])/total
        row['total']=total
    ref=json.loads((DIR/'metrics.json').read_text())[tag]['summary']['z_l1_fractions']['thin_z_l1']
    assert np.isclose(totals['bonus']['regions_pct']['thin'],ref*100,atol=1e-3)
    return totals

if __name__=='__main__':
    summaries={}
    for model in paths:
        summaries[model]=summarize(model)
        print(model,summaries[model],flush=True)
        (DIR/'specificity.json').write_text(json.dumps(summaries,indent=2))
