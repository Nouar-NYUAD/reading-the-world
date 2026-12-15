"""Extract fixed Dreamer RSSM features for linear state/intervention probes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from frozen_latents import FrozenDreamer


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--game',required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--aug',type=int,choices=[0,1],required=True)
    p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--source',required=True)
    p.add_argument('--platform',default='cuda');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);data=Path(a.data)
    assert (data/'completed.json').exists()
    if (out/'extracted.json').exists():return
    game='carobst' if a.game=='obst' else a.game
    train=Path(f'results/dreamerv3/{game}_size50m{"_aug" if a.aug else ""}_seed{a.seed}/train')
    model=FrozenDreamer(train,a.source,a.platform);data_meta=json.loads((data/'completed.json').read_text())
    provenance={'checkpoint':str(model.checkpoint),'checkpoint_sha256':hashlib.sha256(model.checkpoint.read_bytes()).hexdigest(),
        'game':a.game,'training_seed':a.seed,'colour_augmented_dreamer':bool(a.aug),
        'state_names':data_meta['state_names'],'features':'actual policy feature: deterministic RSSM state + sampled categorical state',
        'dimensions':model.deter+model.stoch*model.classes,'dataset_sha256':hashlib.sha256((data/'completed.json').read_bytes()).hexdigest(),
        'prefix_protocol':data_meta['pair_protocol'],'smoke':a.smoke}
    provenance['counterfactual_sd']=data_meta['counterfactual_sd']
    provenance['original_intervention_pairs_verified']=data_meta.get('exact_original_intervention_pairs_verified',False)
    for split in ['train','val','std','rc']:
        X=[];Y=[];E=[];I=[]
        paths=sorted((data/split).glob('ep_*.npz'));assert paths,split
        per_ep=max(1,int(np.ceil((128 if a.smoke else 4096 if split=='train' else 2048)/len(paths))))
        for eid,path in enumerate(paths):
            z=np.load(path);indices=z['indices'];rng=np.random.default_rng(eid)
            chosen=np.sort(rng.choice(indices,min(per_ep,len(indices)),replace=False))
            feats=model.sequence(z['images'],z['previous_actions'],seed=int(z['reset_seed']))
            X.append(feats[chosen]);Y.append(z['states'][chosen]);E.extend([eid]*len(chosen));I.extend(chosen.tolist())
        np.savez_compressed(out/f'{split}.npz',X=np.concatenate(X),Y=np.concatenate(Y),episode=np.asarray(E),index=np.asarray(I))
        print('extracted',a.game,a.seed,a.aug,split,sum(len(x) for x in X),flush=True)
    XA=[];XB=[];SA=[];SB=[];K=[];EP=[]
    for eid,path in enumerate(sorted((data/'cf').glob('ep_*.npz'))):
        z=np.load(path);n=len(z['pair_start'])
        if not n:continue
        factual=model.sequence(z['images'],z['previous_actions'],seed=int(z['reset_seed']))
        for offset in range(0,n,8):
            starts=z['pair_start'][offset:offset+8];ends=z['pair_end'][offset:offset+8]
            prior=np.zeros((len(starts),model.deter+model.stoch*model.classes),np.float32)
            nonzero=starts>0;prior[nonzero]=factual[starts[nonzero]-1]
            actions=np.asarray([z['previous_actions'][start:end+1] for start,end in zip(starts,ends)])
            common_seed=int(z['reset_seed'])+100000+offset
            carry=model.carry(prior)
            _,fa=model.window(z['pair_factual'][offset:offset+8],actions,carry,reset=starts==0,seed=common_seed)
            _,fb=model.window(z['pair_changed'][offset:offset+8],actions,carry,reset=starts==0,seed=common_seed)
            XA.append(fa[:,-1]);XB.append(fb[:,-1])
        SA.append(z['pair_before']);SB.append(z['pair_after']);K.extend(z['pair_kind'].tolist());EP.extend([eid]*n)
        print('intervention features',a.game,a.seed,a.aug,eid,n,flush=True)
    assert XA and len(K)==sum(len(x) for x in XA)
    np.savez_compressed(out/'cf.npz',XA=np.concatenate(XA),XB=np.concatenate(XB),SA=np.concatenate(SA),SB=np.concatenate(SB),kind=np.asarray(K),episode=np.asarray(EP))
    provenance['parameters_sha256_after']=model.verify_frozen();provenance['frozen_parameters_verified']=True
    (out/'extracted.json').write_text(json.dumps(provenance,indent=2)+'\n')


if __name__=='__main__':main()
