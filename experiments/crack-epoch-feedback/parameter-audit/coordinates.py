"""Extract fixed centre coefficients and verify the AdamW update from saved moments."""
import csv
from shared import *


def run():
    r=run_pair(PAIRS[0])[0]; ck=checkpoint(CK/f"warm-{r['seed']}-{r['warm']}.pt")
    layout=read(OUT/'layout.json'); x=np.load(OUT/'coordinate-example.npz')
    old=x['before']; opts=ck['o']; group=opts['param_groups'][0]; ids=group['params']
    past=np.concatenate([opts['state'][i]['exp_avg'].numpy().ravel() for i in ids])
    second=np.concatenate([opts['state'][i]['exp_avg_sq'].numpy().ravel() for i in ids])
    t=int(opts['state'][ids[0]]['step'])+1
    b1,b2=group['betas'];lr=.000075
    results=[]
    for arm in ('random','selected'):
        g=x[arm+'_gradient']; actual=x[arm+'_update']
        update=old*(1-lr*group['weight_decay'])-lr*((b1*past+(1-b1)*g)/(1-b1**t))/(np.sqrt((b2*second+(1-b2)*g*g)/(1-b2**t))+group['eps'])
        pred=update-old
        results.append(dict(arm=arm,step=t,max_abs_error=float(abs(pred-actual).max()),
            relative_error=float(np.linalg.norm(pred-actual)/np.linalg.norm(actual)),
            decay_ratio=float(lr*group['weight_decay']*np.linalg.norm(old)/np.linalg.norm(actual))))
    signs= (x['random_gradient']*x['selected_gradient']<0)
    aligned=(x['random_update']*x['selected_update']>0)
    out=dict(optimizer=results,opposed_gradients=int(signs.sum()),aligned_among_opposed=int((aligned&signs).sum()),n=len(old))
    (OUT/'optimizer-check.json').write_text(json.dumps(out))
    with (OUT/'coordinate-example.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['tensor','index','before','previous_first_moment','random_gradient','selected_gradient','random_after','selected_after','random_delta','selected_delta'])
        offset=0
        for name,size,shape,_ in layout:
            index=tuple((np.array(shape)-1)//2); i=offset+int(np.ravel_multi_index(index,shape))
            w.writerow([name,str(tuple(int(k) for k in index)),old[i],past[i],x['random_gradient'][i],x['selected_gradient'][i],old[i]+x['random_update'][i],old[i]+x['selected_update'][i],x['random_update'][i],x['selected_update'][i]])
            offset+=size
    print(out)


if __name__=='__main__':
    run()
