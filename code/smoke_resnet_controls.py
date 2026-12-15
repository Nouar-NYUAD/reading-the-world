"""Exercise paired initialization, gradients and exact checkpoint round trips."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from resnet_reader import ResNetReader


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    checks=[]
    for nf in [1,3]:
        heads=[];initial_backbones=[]
        for init in ['scratch','imagenet']:
            torch.manual_seed(13)
            model=ResNetReader(dev,8,nf=nf,initialization=init)
            heads.append({k:v.detach().clone() for k,v in model.head.state_dict().items()})
            initial_backbones.append(model.model.conv1.weight.detach().clone())
            frames=np.random.default_rng(0).integers(0,256,(2,64,64*nf,3),dtype=np.uint8)
            before=model.model.conv1.weight.detach().clone()
            opt=torch.optim.AdamW(model.params(1e-4,1e-3))
            loss=model.forward(frames).float().square().mean()
            assert torch.isfinite(loss)
            loss.backward();opt.step()
            assert not torch.equal(before,model.model.conv1.weight)
            model.train_mode(False)
            with torch.no_grad(): expected=model.forward(frames)
            directory=out/f'nf{nf}_{init}';model.save(directory)
            restored=ResNetReader(dev,8,nf=nf,train=False,initialization=init);restored.load(directory)
            with torch.no_grad(): actual=restored.forward(frames)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            checks.append({'nf':nf,'initialization':init,'loss':float(loss.detach()),
                'backbone_updated':True,'save_load_exact':True})
            del model,restored,opt
        assert all(torch.equal(heads[0][k],heads[1][k]) for k in heads[0])
        assert not torch.equal(*initial_backbones)
    record={'device':dev,'checks':checks,'paired_heads_identical':True,
        'backbones_differ_before_training':True}
    (out/'verified.json').write_text(json.dumps(record,indent=2)+'\n');print(record)


if __name__=='__main__':main()
