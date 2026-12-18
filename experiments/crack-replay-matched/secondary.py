from run import *
def run():
    train=Tiles('train');val=Tiles('val')
    held,pos,neg,cutoff=split(train)
    a='foreground'
    for seed in CONF_SEEDS:
        fit(seed,[(a,True)],'conf',train,pos,neg,cutoff)
    d=Tiles('train')
    ix=(held[:,None]*16+np.arange(16)).ravel()
    d.x,d.y,d.ft,d.counts=d.x[ix],d.y[ix],d.ft[ix],d.counts[ix]
    eval_keys([f'conf-{s}-{a}-wide' for s in CONF_SEEDS],val,cutoff,{'holdout':d,'official':Tiles('test')})
if __name__=='__main__':run()
