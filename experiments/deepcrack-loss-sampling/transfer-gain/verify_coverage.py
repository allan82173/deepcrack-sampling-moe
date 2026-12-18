"""Independently reconstruct every epoch's paid decisions, training examples and splits (CPU)."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
SEEDS=(6101,8863,12011)
ACTIVE=(2,4,12,24,40,54)
ARMS=('random','ranked')
N=2160
BS=16

def digest(x):
    return hashlib.sha256(x).hexdigest()

def image_overlap(manifest):
    archive=Path('/tmp/deepcrack-study.zip')
    assert digest(archive.read_bytes())==manifest['zip_sha256']
    contents={}; overlap={}
    with ZipFile(archive) as z:
        for split,files in manifest['files'].items():
            hashes=set()
            for file in files:
                rgb=np.array(Image.open(BytesIO(z.read(file))).convert('RGB'))
                # Normalise portrait orientation exactly as in prepare.py.
                if rgb.shape[0]>rgb.shape[1]:rgb=np.rot90(rgb)
                hashes.add(digest(rgb.tobytes()))
            contents[split]=hashes
    for i,a in enumerate(contents):
        for b in list(contents)[i+1:]:
            overlap[f'{a}__{b}']=len(contents[a]&contents[b])
    return dict(split_distinct_decoded_rgb={k:len(v) for k,v in contents.items()},cross_split_exact_rgb=overlap,
                test_filename_family_overlap=len(manifest['test_prefix_overlap']))

def run(partial):
    manifest=json.loads((ROOT.parent/'manifest.json').read_text())
    parents=manifest['files']['train']; assert len(parents)*8==N
    metadata=image_overlap(manifest)
    assert not any(metadata['cross_split_exact_rgb'].values())
    summary={'archive':metadata,'seeds':{},'epochs':{},'audit_sources_sha256':{}}
    for seed in SEEDS:
        tally=dict(warm_common_batches=135,epochs_verified=0,eligible_offers=0,paired_offers=0,paid_calls_per_policy=0,
            training_presentations=0,training_presentations_post_warm=0,actual_id_differences=0,active_epoch_id_differences=0,
            active_epoch_presentations=0,different_batch_choices=0,evaluated_assignment_gradients_per_policy=0,
            training_probe_gradients_per_policy=0,differing_alternative_in_same_offer=0)
        source=set()
        for ep in range(2,61):
            f=ROOT/str(seed)/f'epoch-{ep:02d}.json'
            if partial and not f.exists():continue
            record=json.loads(f.read_bytes())
            summary['audit_sources_sha256'][str(f.relative_to(ROOT))]=digest(f.read_bytes())
            assert record['seed']==seed and record['epoch']==ep and record['active']==(ep in ACTIVE)
            with np.load(ROOT/'runs'/f'{seed}-hard'/f'select-{ep:02d}.npz') as z:
                drop,hard=z['dropped'],z['added']
            # The legacy hard scheduler inserts a repeated tile for every dropped tile.
            base=np.random.default_rng([seed,ep,9]).permutation(N)
            base[np.argsort(base)[drop]]=hard
            actual={a:base.copy() for a in ARMS}
            coins=np.random.default_rng([seed,ep,81351])
            seen=set(); calls_by_arm={a:0 for a in ARMS}
            gradients={a:0 for a in ARMS}
            pairs=record['pairs']
            assert ep in ACTIVE or not pairs
            assert record['hard_slots']==len(hard)
            assert record['unique_tiles']==len(np.unique(base))
            count_plan_difference=0
            for p in pairs:
                b0,b1=p['batches']; assert b0<b1 and b0//15==b1//15 and not {b0,b1}&seen
                seen.update([b0,b1])
                assert p['random_draw']==coins.integers(2)
                forbidden=set()
                for i,b in enumerate((b0,b1)):
                    left,right=(p['arms'][a]['offers'][i] for a in ARMS)
                    assert left['base_ids']==right['base_ids'] and left['slot']==right['slot']
                    assert left['alternative_tiles']==right['alternative_tiles']
                    block=base[b*BS:(b+1)*BS]
                    assert np.array_equal(block,left['base_ids'])
                    forbidden.update(map(int,block//8))
                    options=left['alternative_tiles']
                    assert 1<=len(options)<=2 and len(set(options))==len(options)
                    assert all(0<=v<N for v in options)
                    forbidden.update(v//8 for v in options)
                    for arm in ARMS:
                        q=p['arms'][arm];offer=q['offers'][i]
                        assert len(offer['all_scores'])==len(options)
                        top=int(np.argmax(offer['all_scores']))
                        assert np.isfinite(offer['all_scores']).all() and offer['score']==offer['all_scores'][top]
                        ids=block.copy();ids[offer['slot']]=options[top]
                        assert np.array_equal(ids,offer['selected_ids']) and np.sum(ids!=block)==1
                        gradients[arm]+=len(options)+1
                        if i==q['picked']:
                            actual[arm][b*BS:(b+1)*BS]=ids
                            calls_by_arm[arm]+=1
                panel=set(p['panel_ids'])
                assert len(panel)==len(p['panel_ids'])==12 and min(panel)>=0 and max(panel)<len(parents)
                assert not panel&forbidden
                source.update(panel)
                rnd=p['arms']['random']['picked'];rank=p['arms']['ranked']['picked']
                assert rnd==p['random_draw'] and rank==np.argmax([u['score'] for u in p['arms']['ranked']['offers']])
                if rnd!=rank:
                    tally['different_batch_choices']+=1
                else:
                    a,b=(p['arms'][k]['offers'][rnd]['selected_ids'] for k in ARMS)
                    tally['differing_alternative_in_same_offer']+=int(a!=b)
                count_plan_difference+=int(rnd!=rank)
            assert all(x==len(pairs) for x in calls_by_arm.values()) and gradients['random']==gradients['ranked']
            for a,ids in actual.items():
                assert len(set(ids))==record['unique_tiles']
                assert (ids!=base).sum()==record['changed_slots'][a]==len(pairs)
                assert np.array_equal(np.sort(np.bincount(ids,minlength=N)),np.sort(np.bincount(base,minlength=N)))
            difference=int(np.count_nonzero(actual['random']!=actual['ranked']))
            assert difference==0 or ep in ACTIVE
            parent_counts=[np.bincount(ids//8,minlength=len(parents)) for ids in actual.values()]
            counts=[np.bincount(ids,minlength=N) for ids in actual.values()]
            if ep in ACTIVE:
                tally['active_epoch_presentations']+=N;tally['active_epoch_id_differences']+=difference
            t=dict(active=ep in ACTIVE,eligible=int(record['eligible']),pairs=len(pairs),different_batch_choices=count_plan_difference,
                training_tiles_per_arm=N,unique_tiles_per_arm=record['unique_tiles'],max_visits_per_tile=int(max(counts[0])),
                tile_repeat_histogram=np.bincount(counts[0]).tolist(),
                distinct_source_originals_by_arm=dict(zip(ARMS,map(int,map(np.count_nonzero,parent_counts)))),
                differing_training_positions=difference,source_frequency_total_variation=float(np.sum(np.abs(parent_counts[0]-parent_counts[1]))/(2*N)))
            summary['epochs'][f'{seed}:{ep}']=t
            tally['epochs_verified']+=1;tally['training_presentations_post_warm']+=N
            tally['actual_id_differences']+=difference;tally['eligible_offers']+=int(record['eligible'])
            tally['paired_offers']+=2*len(pairs);tally['paid_calls_per_policy']+=len(pairs)
            tally['evaluated_assignment_gradients_per_policy']+=gradients['ranked']
            tally['training_probe_gradients_per_policy']+=len(pairs)
        if not tally['epochs_verified']:continue
        tally['unique_training_origins_in_probe_panels']=len(source)
        tally['training_presentations']=N+tally['training_presentations_post_warm']
        tally['fraction_changed_even_if_counting_equal_warm']=tally['actual_id_differences']/tally['training_presentations']
        summary['seeds'][str(seed)]=tally
    out=ROOT/('coverage-partial.json' if partial else 'coverage.json')
    out.write_text(json.dumps(summary,indent=2))
    print(out.name,metadata,[(k,v['paid_calls_per_policy']) for k,v in summary['seeds'].items()])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true')
    run(p.parse_args().partial)
