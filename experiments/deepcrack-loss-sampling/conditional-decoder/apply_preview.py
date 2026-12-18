"""Deploy the fixed pre-update preview rule if it passed both historical seeds."""
import json
import os
from pathlib import Path
import numpy as np
import torch
import bn_preview as preview
from prospective import write_json
from reference import SEEDS, STORAGE
from replay import update

fit = preview.fit
ROOT = Path(__file__).resolve().parent

def run(seed, train, native, features):
    folder = ROOT / str(seed)
    model, optimizer = fit.init(seed, 'mps')
    resume = folder / 'preview-resume.pt'
    first = 2
    if resume.exists():
        saved = torch.load(resume, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['opt'])
        first = saved['epoch'] + 1
    for epoch in range(first, 61):
        start = fit.tick()
        ids, dropped, hard, pos, alternatives, refs = fit.prepare(seed, epoch, features[:, 0])
        proposed, used = hard.copy(), np.isin(np.arange(fit.N), hard)
        ag, rr = fit.rng(seed, epoch, 77), fit.rng(seed, epoch, 1331)
        shared_seconds = fit.tick() - start
        start = fit.tick()
        panels = [fit.batch(train, ref, True) for ref in refs] if epoch <= fit.END else []
        panel_order = fit.rng(seed,epoch,64291).permutation(len(native[0]))
        exclude_refs = np.unique(np.asarray(refs).ravel() // 8)
        select_seconds = fit.tick() - start
        train_seconds = 0.
        decisions = []
        for b in range(fit.N // fit.BS):
            base = ids[b*fit.BS:(b+1)*fit.BS]
            order = base.copy()
            a = (ag.random()<.5, ag.random()<.5, torch.tensor(
                ag.uniform(-1,1,(fit.BS,1,1,1)).astype('float32')*.5,device='mps'))
            start = fit.tick()
            js = np.flatnonzero(pos // fit.BS == b) if epoch <= fit.END else []
            if len(js):
                original_used, original_add = used.copy(), proposed[js].copy()
                records = fit.select(model,optimizer,train,panels,order,js,hard,proposed,used,
                                     pos,alternatives,dropped,a,rr)
                if np.any(base != order):
                    forbidden = np.unique(np.r_[base//8, order//8, dropped[js]//8, exclude_refs])
                    photos = panel_order[~np.isin(panel_order, forbidden)][:preview.PANEL_SIZE]
                    panel = tuple(field[photos] for field in native)
                    rand_loss = preview.shadow(model, train, base, a, panel)
                    decoder_loss = preview.shadow(model, train, order, a, panel)
                    use = decoder_loss < rand_loss
                    decisions.append(dict(batch=b, decoder_proposed=True, accepted=use, proxy=rand_loss-decoder_loss))
                    if not use:
                        used[:] = original_used
                        proposed[js] = original_add
                        order[:] = base
                elif records:
                    decisions.append(dict(batch=b, decoder_proposed=False, accepted=False))
            select_seconds += fit.tick() - start
            start = fit.tick()
            update(model,optimizer,train,order,a,(epoch-1)*135+b+1)
            train_seconds += fit.tick() - start
        assert len(set(proposed)) == len(hard) and not np.intersect1d(proposed,dropped).size
        if epoch > fit.END:
            assert np.array_equal(proposed,hard)
        write_json(folder/f'preview-epoch-{epoch:02}.json',dict(seed=seed,epoch=epoch,changed_slots=int(np.sum(proposed!=hard)),
            fit_sec=train_seconds,selection_sec=select_seconds,common_sec=shared_seconds,decisions=decisions))
        state = {n:v.cpu() for n,v in model.state_dict().items()}
        if epoch in (5,60):
            torch.save(state,folder/f'preview-{epoch:02}.pt')
        tmp = resume.with_suffix('.part')
        torch.save(dict(epoch=epoch, model=state,opt=optimizer.state_dict()),tmp)
        os.replace(tmp,resume)
        if epoch<=5 or epoch%10==0:
            print(seed,epoch,len(decisions),flush=True)


def main():
    hist = json.loads((ROOT/'bn-preview-summary.json').read_text())
    eligible = all(hist[str(s)]['roc_auc']>.6 for s in preview.ORIGINAL)
    print('development inclusion criterion',eligible,flush=True)
    if not eligible:
        return
    fit.RUNS = STORAGE
    train = fit.data('train')
    manifest = json.loads((ROOT.parent/'manifest.json').read_text())
    native = preview.image_arrays(train,manifest)
    features = np.load(fit.CACHE/'features.npy')
    for seed in SEEDS:
        run(seed,train,native,features)
    import sys
    sys.path.insert(0,str(ROOT))
    import endpoint
    assert Path(endpoint.__file__).resolve()==ROOT/"endpoint.py"
    endpoint.ARMS = ('hard','early','gate','simple','preview')
    endpoint.main(suffix='-with-preview')
if __name__=='__main__':
    main()
