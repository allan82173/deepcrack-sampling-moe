"""Apply an operating-point transfer score to the between-batch decision only."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

import train_transfer as main

ROOT=Path(__file__).resolve().parent
POLICY='operating_gate'


def augments(seed,epoch):
    rng=main.fit.rng(seed,epoch,77)
    return [(rng.random()<.5,rng.random()<.5,torch.tensor(
        rng.uniform(-1,1,(main.fit.BS,1,1,1)).astype('float32')*.5,device='mps')) for _ in range(main.BATCHES)]


def training(seed,ds,native,features):
    folder=ROOT/str(seed)
    destination=folder/POLICY
    destination.mkdir(exist_ok=True)
    state=main.fit.init(seed,'mps')
    resume=destination/'resume.pt'
    first=2
    if resume.exists():
        ck=torch.load(resume,map_location='cpu',weights_only=False)
        state[0].load_state_dict(ck['model']);state[1].load_state_dict(ck['opt'])
        first=ck['epoch']+1
    for ep in range(first,61):
        archived_path=folder/f'epoch-{ep:02}.json'
        archive_bytes=archived_path.read_bytes()
        previous=json.loads(archive_bytes)
        start=main.fit.tick()
        ids,drop,hard,pos,opts,_=main.fit.prepare(seed,ep,features[:,0])
        aug=augments(seed,ep)
        eligible,pairs=main.proposals(seed,ep,ids,hard,drop,pos,opts) if ep in main.ACTIVE else ({},[])
        pair_starts={a:(a,b) for a,b in pairs}
        common_seconds=main.fit.tick()-start
        archived={tuple(v['batches']):v for v in previous['pairs']}
        assert list(archived)==pairs and previous['eligible']==len(eligible)
        # Check that the control does exactly the same within-offer BCE argmax
        # and chooses its opportunity entirely independently of both score types.
        coin=main.fit.rng(seed,ep,81351)
        for pair in pairs:
            trial=archived[pair]
            assert trial['random_draw']==trial['arms']['random']['picked']==int(coin.integers(2))
            for b,offer in zip(pair,trial['arms']['random']['offers']):
                entry=eligible[b]
                assert offer['slot']==entry['slot'] and np.array_equal(offer['base_ids'],entry['base'])
                assert offer['alternative_tiles']==[int(q[entry['slot']]) for q in entry['alt']]
                idx=int(np.argmax(offer['all_scores']))
                assert np.array_equal(offer['selected_ids'],entry['alt'][idx])
        records=[]
        train_seconds=selection_seconds=0.
        applied=ids.copy()
        for b in range(main.BATCHES):
            step=(ep-1)*main.BATCHES+b+1
            if b in pair_starts:
                start=main.fit.tick()
                pair=pair_starts[b]
                forbidden=set()
                for when in pair:
                    for proposed in [eligible[when]['base'],*eligible[when]['alt']]:
                        forbidden.update(map(int,proposed//8))
                photos=main.fit.rng(seed,ep,9816+b).choice(
                    np.setdiff1d(np.arange(len(native[0])),list(forbidden)),main.PANEL_SIZE,replace=False)
                panel=main.fit.batch(native,photos,True)
                panel_seconds=main.fit.tick()-start
                assert np.array_equal(archived[pair]['panel_ids'],photos)
                offers,bce_time,op_time=main.score_offers(state,ds,eligible,pair,aug,step,panel,True)
                start=main.fit.tick()
                # Each offer exposes the operating score only for the native BCE winner.
                for entry in offers:
                    ix=int(np.argmax(entry['all_scores']))
                    assert entry['operating_score']==entry['all_operating_scores'][ix]
                    assert entry['selected_ids'][entry['slot']]==entry['alternative_tiles'][ix]
                scores=[o['operating_score'] for o in offers]
                assert np.isfinite(scores).all()
                pick=int(np.argmax(scores))  # same first-index tie convention as native BCE policy
                chosen=pair[pick]
                applied[chosen*main.fit.BS:(chosen+1)*main.fit.BS]=offers[pick]['selected_ids']
                chooser_seconds=main.fit.tick()-start
                selection_seconds+=panel_seconds+bce_time+op_time+sum(o['seconds'] for o in offers)+chooser_seconds
                records.append(dict(batches=list(pair),picked=pick,random_draw=archived[pair]['random_draw'],
                     bce_choice_on_own_state=int(np.argmax([o['score'] for o in offers])),
                     panel_ids=photos.tolist(),offers=offers,anchor_seconds=bce_time,
                     operating_anchor_seconds=op_time,panel_seconds=panel_seconds,chooser_seconds=chooser_seconds))
            start=main.fit.tick()
            main.update(*state,ds,applied[b*main.fit.BS:(b+1)*main.fit.BS],aug[b],step)
            train_seconds+=main.fit.tick()-start
        unique=len(np.unique(applied))
        assert unique==previous['unique_tiles'] and int(np.sum(applied!=ids))==len(pairs)
        hist=np.bincount(applied,minlength=main.fit.N)
        np.testing.assert_array_equal(np.sort(hist),np.sort(np.bincount(ids,minlength=main.fit.N)))
        result=dict(seed=seed,epoch=ep,policy=POLICY,common_seconds=common_seconds,
                    fit_seconds=train_seconds,selection_seconds=selection_seconds,unique_tiles=unique,
                    substitutions=len(pairs),eligible=len(eligible),pairs=records,
                    visit_histogram=np.bincount(hist).tolist(),
                    primary_epoch_sha256=hashlib.sha256(archive_bytes).hexdigest())
        main.atomic_json(destination/f'epoch-{ep:02}.json',result)
        weights={name:x.detach().cpu() for name,x in state[0].state_dict().items()}
        if ep in main.SNAPSHOTS:
            path=folder/f'{POLICY}-{ep:02}.pt'
            tmp=path.with_suffix('.part');torch.save(weights,tmp);os.replace(tmp,path)
        tmp=resume.with_suffix('.part')
        torch.save(dict(epoch=ep,model=weights,opt=state[1].state_dict()),tmp);os.replace(tmp,resume)
        if ep in main.ACTIVE or ep%5==0:
            print(seed,ep,len(records),round(train_seconds,2),round(selection_seconds,2),flush=True)


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,choices=main.SEEDS,default=main.SEEDS)
    seeds=parser.parse_args().seeds
    main.fit.RUNS=main.STORAGE
    ds=main.fit.data('train')
    native=main.image_arrays(ds,json.loads((ROOT.parent/'manifest.json').read_text()))
    features=np.load(main.fit.CACHE/'features.npy')
    for seed in seeds:
        training(seed,ds,native,features)
    if all((ROOT/str(seed)/f'{POLICY}-60.pt').is_file() and
           (ROOT/str(seed)/POLICY/'epoch-60.json').is_file() for seed in main.SEEDS):
        (ROOT/'operating.complete').write_text('Three prospective operating criterion policies complete.\n')

if __name__=='__main__':
    run()
