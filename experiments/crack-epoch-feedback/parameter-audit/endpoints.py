"""Use original locked models, masks and calibration. Never tune on the held-out parents."""
import json
from shared import *
from evaluate import ZERO, RES


@torch.inference_mode()
def pixel_bits(model, dataset, parent, cutoff, threshold):
    ids = parent*16 + np.arange(16)
    raw = logits(model, dataset.inputs(ids)).cpu().numpy()
    score = np.clip(np.rint(raw*RES)+ZERO, 0, 16383)
    thin = dataset.y[ids].astype(bool) & (dataset.ft[ids,1]<=cutoff)[:,None,None]
    return (score[thin] > threshold)


def run():
    dataset,pos,_,parents,cut = parts()
    orig = np.load(ART/'confirmation-paired-counts.npz')
    assert np.array_equal(orig['parents'], parents)
    thin_idx = np.flatnonzero(orig['random'][0,:,5]>0)
    model,_ = create(1009)
    model.eval()
    layout = schema(model)
    (OUT/'layout.json').write_text(json.dumps(layout))
    trajectories, counts, exposure = [], [], []
    for s,pair in enumerate(PAIRS):
        runs = run_pair(pair)
        seed, warm = runs[0]['seed'], runs[0]['warm']
        initial = state_vector(checkpoint(CK/f'warm-{seed}-{warm}.pt')['m'],layout)
        norms = []
        for best in [True,False]:
            weights = [state_vector(checkpoint(CK/Path((r['best_validation_checkpoint'] if best else r)['checkpoint']).name),layout) for r in runs]
            norms.append(moments(weights[0]-initial,weights[1]-initial,layout))
        trajectories.append(norms)
        arms = []
        for r in runs:
            model.load_state_dict(checkpoint(CK/Path(r['checkpoint']).name))
            arms.append([pixel_bits(model,dataset,parents[j],cut,r['threshold']) for j in thin_idx])
        row = []
        for i,j in enumerate(thin_idx):
            a,b=arms[0][i],arms[1][i]
            assert a.sum()==orig['random'][s,j,4] and b.sum()==orig['candidate'][s,j,4]
            row.append([(a&b).sum(), (~a&b).sum(), (a&~b).sum(), (~a&~b).sum()])
        counts.append(row)
        epochs=[]
        active=ART/pair[1]['label']
        for e in sorted(active.glob('select-*.json')):
            state=read(e)
            added=np.array(state['added']); dropped=np.array(state['dropped'])
            batch=np.load(active/e.name.replace('select','epoch').replace('json','npz'))['batches']
            if len(batch)!=len(pos)//4:
                continue
            seen=batch[:,:4].ravel()
            selected_pixels=dataset.counts[seen].sum()
            removed=dataset.counts[dropped].sum(); extra=dataset.counts[added].sum()
            epochs.append([len(added),float(extra/len(added)),float(removed/len(dropped)),float(selected_pixels/(selected_pixels+removed-extra)-1)])
        exposure.append(np.mean(epochs,axis=0))
        print('endpoint',seed,flush=True)
    np.savez_compressed(OUT/'endpoint.npz',movement=trajectories,pixel_transitions=counts,
                        exposure=exposure,parents=parents[thin_idx],seeds=[run_pair(p)[0]['seed'] for p in PAIRS])


if __name__=='__main__':
    run()
