"""Training entry point for an isolated reproduction using the prepared cache."""
import argparse
import torch
from common import R, v
from model import CrackMoE
import loop
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=['A','B','C','e1'])
    args=parser.parse_args()
    torch.set_num_threads(2)
    assert torch.backends.mps.is_available(), 'Training requires PyTorch MPS.'
    v.CACHE=loop.CACHE=R/'reproduction/cache'
    v.RUNS=loop.RUNS=R/'reproduction'
    assert (v.CACHE/'ready.txt').is_file(), 'Run prepare_cache.py on the DeepCrack archive first.'
    name='e1-w6-uniform' if args.arm=='e1' else 'six-'+args.arm
    if args.arm in ('B','C'):
        loop.run(1201,name,60,model_cls=CrackMoE)
    else:
        v.ARMS[name]=dict(v.ARMS['v2-moe-w6-thinsamp4x'], sampler=None)
        v.run(1201,name,60,model_cls=CrackMoE if args.arm=='A' else v.HighResMoEUNet, validation_only=True)
