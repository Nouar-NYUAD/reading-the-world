"""Read the actual DreamerV3 RSSM policy features without constructing an optimizer.

Only enc/ and dyn/ parameters from an existing trusted training checkpoint are
loaded. Ninjax forbids parameter creation and modification during extraction.
Observations and the action that preceded each observation use native timing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np


class FrozenDreamer:
    def __init__(self, train_directory, source, platform='cuda'):
        sys.path.insert(0,str(Path(source).resolve()))
        import elements
        import jax
        import jax.numpy as jnp
        import ninjax as nj
        from embodied.jax import internal
        from dreamerv3 import rssm
        self.jax,self.jnp=jax,jnp
        directory=Path(train_directory)
        config=elements.Config.load(str(directory/'config.yaml'))
        internal.setup(platform=platform,compute_dtype=jnp.bfloat16,prealloc=False,
                       transfer_guard=False,gpuflags=False,compilation_cache=False)
        latest=(directory/'ckpt/latest').read_text().strip()
        self.checkpoint=directory/'ckpt'/latest/'agent.pkl'
        with self.checkpoint.open('rb') as stream:record=pickle.load(stream)
        params={k:np.asarray(v) for k,v in record['params'].items()
                if k.startswith(('enc/','dyn/'))}
        assert params and any(k.startswith('enc/') for k in params) and any(k.startswith('dyn/') for k in params)
        self.initial_hash=self.digest(params)
        self.params=jax.device_put(params)
        self.encoder=rssm.Encoder({'image':elements.Space(np.uint8,(64,64,3))},
                                 **config.agent.enc.simple,name='enc')
        self.dynamics=rssm.RSSM({'action':elements.Space(np.float32,(2,),-1,1)},
                               **config.agent.dyn.rssm,name='dyn')
        self.deter=int(config.agent.dyn.rssm.deter)
        self.stoch=int(config.agent.dyn.rssm.stoch)
        self.classes=int(config.agent.dyn.rssm.classes)

        def forward(carry,images,previous_actions,first):
            _,_,tokens=self.encoder({}, {'image':images},first,training=False,single=True)
            carry,_,features=self.dynamics.observe(carry,tokens,
                {'action':previous_actions},first,training=False,single=True)
            # This is the same deter + sampled stoch feature used by Agent.feat2tensor.
            x=jnp.concatenate([features['deter'].astype(jnp.float32),
                features['stoch'].reshape((*first.shape,-1)).astype(jnp.float32)],-1)
            return carry,x
        pure=nj.pure(forward)
        def sequence(params,carry,images,previous,first,key):
            # This Ninjax version drops accessed-state tracking in its own scan
            # when both create and modify are False. Scan read-only single
            # observation calls directly, preserving both prohibitions.
            keys=jax.random.split(key,images.shape[1])
            def step(carry,inputs):
                image,action,reset,rng=inputs
                _,(carry,feature)=pure(params,carry,image,action,reset,
                    seed=rng,create=False,modify=False)
                return carry,feature
            last,features=jax.lax.scan(step,carry,
                (images.swapaxes(0,1),previous.swapaxes(0,1),first.swapaxes(0,1),keys))
            return params,(last,features.swapaxes(0,1))
        self.apply=jax.jit(sequence)

    @staticmethod
    def digest(params):
        h=hashlib.sha256()
        for k,v in sorted(params.items()):
            a=np.asarray(v);h.update(k.encode());h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
        return h.hexdigest()

    def carry(self, features=None, batch=1):
        if features is None:
            return self.dynamics.initial(batch)
        f=np.asarray(features)
        assert f.ndim==2 and f.shape[1]==self.deter+self.stoch*self.classes
        return {'deter':self.jnp.asarray(f[:,:self.deter],self.jnp.bfloat16),
                'stoch':self.jnp.asarray(f[:,self.deter:].reshape(-1,self.stoch,self.classes),self.jnp.bfloat16)}

    def window(self,images,previous_actions,carry=None,reset=False,seed=0):
        images=np.asarray(images,np.uint8);previous_actions=np.asarray(previous_actions,np.float32)
        assert images.ndim==5 and images.shape[2:]==(64,64,3)
        assert previous_actions.shape==images.shape[:2]+(2,)
        first=np.zeros(images.shape[:2],bool);first[:,0]=reset
        carry=self.carry(batch=len(images)) if carry is None else carry
        params,(last,features)=self.apply(self.params,carry,self.jax.device_put(images),
            self.jax.device_put(previous_actions),self.jax.device_put(first),
            self.jax.random.PRNGKey(seed))
        # pure() returned the same state; never replace it with a trained state.
        assert params.keys()==self.params.keys()
        return last,np.asarray(self.jax.device_get(features))

    def sequence(self,images,previous_actions,seed=0,chunk=64):
        carry=None;features=[]
        for start in range(0,len(images),chunk):
            x=images[start:start+chunk];a=previous_actions[start:start+chunk];n=len(x)
            # Pad only the final chunk; padded states are never used as examples.
            if n<chunk:
                x=np.concatenate([x,np.repeat(x[-1:],chunk-n,axis=0)])
                a=np.concatenate([a,np.zeros((chunk-n,2),np.float32)])
            carry,f=self.window(x[None],a[None],carry,reset=start==0,seed=seed+start)
            features.append(f[0,:n])
        return np.concatenate(features)

    def verify_frozen(self):
        actual=self.digest(self.jax.device_get(self.params))
        assert actual==self.initial_hash,'Frozen Dreamer parameters changed'
        return actual


def main():
    p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--source',required=True)
    p.add_argument('--platform',default='cpu');p.add_argument('--out',required=True);a=p.parse_args()
    model=FrozenDreamer(a.train,a.source,a.platform)
    images=np.random.default_rng(0).integers(0,256,(1,4,64,64,3),dtype=np.uint8)
    actions=np.zeros((1,4,2),np.float32)
    _,one=model.window(images,actions,reset=True,seed=9)
    _,two=model.window(images,actions,reset=True,seed=9)
    assert np.isfinite(one).all() and np.array_equal(one,two)
    assert one.shape==(1,4,model.deter+model.stoch*model.classes)
    prior=model.carry(one[:,1]);_,branch=model.window(images[:,2:],actions[:,2:],prior,seed=11)
    assert np.isfinite(branch).all()
    record={'checkpoint':str(model.checkpoint),'feature_shape':list(one.shape),
        'exact_repeatability_with_fixed_rng':True,'parameters_sha256':model.verify_frozen(),
        'parameter_creation_allowed':False,'parameter_modification_allowed':False,'platform':a.platform}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
