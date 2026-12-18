"""Compare changes from a uniform baseline with and without informative repeat scores."""
from endpoints import pixel_bits
from shared import *


def run():
    data,_,_,parents,cut=parts()
    same=read(ART/'secondary-score-vs-shuffle-test.json')['arms']
    ref=np.load(ART/'secondary-score-vs-shuffle-paired-counts.npz')
    base=np.load(ART/'confirmation-paired-counts.npz')
    assert np.array_equal(base['parents'],ref['parents'])
    thin=np.flatnonzero(base['random'][0,:,5]>0)
    model,_=create(1009); model.eval(); layout=schema(model)
    results=[]
    for i,row in enumerate(same):
        assert row[1]['label']==PAIRS[i][1]['label']
        labels=[PAIRS[i][0]['label'],row[0]['label'],row[1]['label']]
        r=read(ART/labels[0]/'result.json');seed=r['seed']
        start=state_vector(checkpoint(CK/f"warm-{seed}-{r['warm']}.pt")['m'],layout)
        offsets=[]; mask=[]
        for j,label in enumerate(labels):
            r=read(ART/label/'result.json')
            params=checkpoint(CK/Path(r['checkpoint']).name)
            offsets.append(state_vector(params,layout)-start)
            model.load_state_dict(params)
            bits=[pixel_bits(model,data,parents[t],cut,r['threshold']) for t in thin]
            expected=[base['random'],ref['random'],ref['candidate']][j][i,thin,4]
            assert np.array_equal([b.sum() for b in bits],expected)
            mask.append(np.concatenate(bits))
        line=[]
        for a,b in ((0,1),(0,2),(1,2)):
            l,r=mask[a],mask[b]
            g=moments(offsets[a],offsets[b],layout).sum(0)
            line.append(dict(gain=float((~l&r).mean()),loss=float((l&~r).mean()),
                             cos=float(cosine(g)),difference=float(np.sqrt(g[3]))))
        results.append(dict(seed=seed,labels=labels,comparisons=line))
    (OUT/'repeat-control.json').write_text(json.dumps(results))
    print('paired placebo check',len(results),flush=True)


if __name__=='__main__':
    run()
