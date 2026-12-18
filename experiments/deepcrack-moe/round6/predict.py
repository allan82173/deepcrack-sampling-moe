"""Write a binary PNG on CPU using the preselected validation operating point."""
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from model import CrackMoE

@torch.inference_mode()
def predict(path, destination, arm):
    root=Path(__file__).resolve().parent
    if arm == 'e1':
        import sys
        sys.path.insert(0, str(root.parent))
        from train_moe_v2 import HighResMoEUNet
        model=HighResMoEUNet()
        ck=root.parent/'followup/1201-e1-w6-uniform/final.pt'
    else:
        model=CrackMoE()
        ck=root/'1201-six-C/final.pt'
    threshold=json.loads((root/'results.json').read_text())['rows'][arm]['val_bin']
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
    model.eval()
    with Image.open(path) as im:
        rgb=np.array(im.convert('RGB'))
    x=torch.from_numpy(rgb).permute(2,0,1).float()[None]/255
    h,w=x.shape[-2:]
    if h%16 or w%16:
        x=F.pad(x,(0,-w%16,0,-h%16),mode='replicate')
    z=model(x)[0,:h,:w]
    binary=(torch.round(z.sigmoid()*2047)>=threshold).byte().numpy()
    with open(destination,'xb') as output:
        Image.fromarray(binary*255).save(output,format='PNG')
    print(arm,path,'=>',destination,'size',w,h,'crack pixels',int(binary.sum()))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image')
    parser.add_argument('output')
    parser.add_argument('--model',choices=['e1','C'],default='C')
    args=parser.parse_args()
    torch.set_num_threads(2)
    predict(args.image,args.output,args.model)
