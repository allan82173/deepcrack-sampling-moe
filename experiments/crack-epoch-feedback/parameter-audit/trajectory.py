"""Follow actual logged batches in order. Keep per-tensor step lengths for every
update and full-model paired displacement at fixed landmarks. Check against history.
"""
import copy
from shared import *
from core import Tiles, probe_ids, probe, train_step


def squared_by_tensor(x, starts):
    return np.add.reduceat(np.square(x,dtype=np.float64), starts)


def replay(pair, full, data, val):
    runs=run_pair(pair)
    seed,warm=runs[0]['seed'],runs[0]['warm']
    ck=checkpoint(CK/f'warm-{seed}-{warm}.pt')
    saved_moves=[]; panels=[]; original_errors=[]; step_norms=[]; diffs=[]
    mk,_=create(seed); layout=schema(mk); del mk
    start=state_vector(ck['m'],layout)
    starts=np.cumsum([0]+[s for _,s,_,_ in layout[:-1]])
    for arm,(base,result) in enumerate(zip(pair,runs)):
        model,opt=create(seed)
        model.load_state_dict(ck['m']); opt.load_state_dict(copy.deepcopy(ck['o']))
        for pg in opt.param_groups:
            pg['lr']=.000075
        panel=probe_ids(val)
        folder=ART/base['label']; steps=0; previous=start
        snapshots={}; measures={}; comparisons=[]; lengths=[]
        for ep in range(warm+1,result['final_epoch']+1):
            if not full and ep>warm+1:
                break
            path=folder/f'epoch-{ep}.npz'
            if not path.is_file():
                continue
            with np.load(path) as record:
                batches=record['batches']; loss_history=record['positive_losses'].reshape(-1,4)
            model.train(); torch.manual_seed(seed*1000+ep)
            for i,batch in enumerate(batches):
                observed=train_step(model,opt,data,batch)
                comparisons.append(float(np.abs(observed-loss_history[i]).max()))
                now=vector(model); lengths.append(squared_by_tensor(now-previous,starts)); previous=now
                steps+=1
                if steps in (1,2,4,8,16,32,64,128) or (i==len(batches)-1):
                    snapshots[steps]=now-start
                    measures[steps]=probe(model,val,panel)
            print(seed,arm,ep,steps,'max loss error',max(comparisons),flush=True)
        step_norms.append(np.asarray(lengths)); original_errors.append(comparisons)
        saved_moves.append(snapshots); panels.append(measures)
        if full:
            ref=state_vector(checkpoint(CK/Path(result['checkpoint']).name),layout)
            diffs.append([np.max(np.abs(previous-ref)),np.linalg.norm(previous-ref)/np.linalg.norm(ref-start)])
            assert steps==result['steps']
    both=sorted(saved_moves[0].keys() & saved_moves[1].keys())
    geometry=[moments(saved_moves[0][i],saved_moves[1][i],layout) for i in both]
    probs=[[panels[k][i] for k in (0,1)] for i in both]
    np.savez_compressed(OUT/f'trajectory-{seed}.npz',steps=both,geometry=geometry,probes=probs,
                        random_step_norm_sq=step_norms[0],selected_step_norm_sq=step_norms[1],
                        random_loss_errors=original_errors[0],selected_loss_errors=original_errors[1],
                        endpoint_errors=diffs)


if __name__=='__main__':
    data,_,_,_,_=parts(); val=Tiles('val')
    for j in (1,2,0):
        replay(PAIRS[j],j==0,data,val)
