"""Paired DAgger control for the explicit-state bottleneck.

Both policies share an existing state-supervised DINOv2+LoRA reader, frozen
throughout this experiment. Equal-width MLP heads consume either two predicted
physical states or two visual feature vectors before the reader's state head.
They receive exactly the same observation/teacher-label dataset: teacher rollout
at iteration 0, then balanced rollouts of both students, with beta=0.3 teacher
mixing, for two further iterations. This tests the bottleneck conditional on
state-supervised features; it is not an action-only encoder training experiment.

Run from the project root. Raw labels include executed actions for replay.
"""
import argparse
from collections import deque
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'lunar'), str(ROOT/'code')]


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)


class Environment:
    def __init__(self, game, seed, device):
        import torch
        self.game, self.seed, self.device = game, seed, device
        suffix = '' if seed == 0 else f'_seed{seed}'
        self.feature = None
        if game == 'obst':
            os.environ['CR_OBST'] = '1'; os.environ['CR_DEVICE'] = device
            import common as C
            import encoders as E
            import distill
            import dynamics
            self.C = C
            self.reader_path = f'results/vlmft/dino_obst_nz{suffix}'
            self.reader = E.make_encoder('dinostate:'+self.reader_path)
            module = self.reader.rd
            self.pool, X, Y, self.dim, fallback = distill.load_pool(
                'truerich', 'data/states_truerich_obst.npz', 300)
            self.reader.fallback = fallback
            self.wm = dynamics.make_dynamics('mlp', X, Y, seed=seed)
            self.reward = dynamics.StateReward(X, Y, self.dim)
            self.wm_path = 'data/states_truerich_obst.npz'
            self.action_dim, self.limit, self.repeat = 3, 250, C.REPEAT
            self.teacher_args = SimpleNamespace(P=15,n_cand=64,n_iter=6,n_elite=8,
                prior_k=8,pessimism=3.,action3=False,c_road=0.,c_obst=0.,
                strategy='trajretrieval',H=200,traj_stride=3,value='')
        else:
            os.environ['GAME'] = {'lunar':'ll_common','reacher':'rc_common','bic':'bic_common'}[game]
            self.L = importlib.import_module(os.environ['GAME'])
            import ll_reader
            import ll_plan
            self.reader_path = f'results/{game}/readers/dino{suffix}'
            self.reader = ll_reader.Reader(self.reader_path, dev=device)
            module = self.reader.model.m
            self.wm_path = (f'results/{game}/wm_seed{seed}.pt' if seed else
                            'results/lunar/wm_mlp_v2.pt' if game == 'lunar' else
                            f'results/{game}/wm_mlp.pt')
            self.wm = ll_plan.WorldModel(self.wm_path)
            self.dim = len(self.L.STATE_NAMES)
            self.action_dim, self.limit, self.repeat = 2, 500, self.L.REPEAT
        # The hook observes the exact vector used by the existing state head;
        # no alternative feature preprocessing or second encoder pass is used.
        module.model.requires_grad_(False).eval()
        module.head.requires_grad_(False).eval()
        assert not any(p.requires_grad for p in module.model.parameters())
        module.head.register_forward_pre_hook(self.capture)
        self.module = module
        self.artifact_hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in Path(self.reader_path).rglob('*') if p.is_file()}

    def capture(self, module, inputs):
        self.feature = inputs[0][0].detach().float().cpu().numpy().copy()

    def read(self):
        if self.game == 'obst':
            state = self.reader.encode(self.obs, self.C.true_state(self.env))
        else:
            state = self.reader.step(self.L.frame(self.env, self.colours))
        assert self.feature is not None and np.isfinite(self.feature).all()
        assert np.isfinite(state).all()
        # Features are stored at float16 precision and rounded identically at
        # inference, avoiding a train/test storage-precision mismatch.
        feature = self.feature.astype(np.float16).astype(np.float32)
        return np.asarray(state,np.float32), feature

    def reset(self, reset_seed, recolour, rng):
        if self.game == 'obst':
            from mpc_drive import CEMCtl
            self.env = self.C.make_env()
            self.obs = self.C.reset_track(self.env, reset_seed, recolour)
            for _ in range(self.C.SKIP_START):
                self.obs, *_ = self.env.step(np.zeros(3,np.float32))
            self.reader.reset()
            self.teacher = CEMCtl(self.wm,self.pool,self.dim,self.teacher_args,rng,self.reward)
            true = self.C.rich_state(self.env)
        else:
            import ll_plan
            self.env = self.L.make_env(); true, _ = self.env.reset(seed=reset_seed)
            self.colours = self.L.recolour_colours(reset_seed) if recolour else None
            self.reader.reset(self.L.frame(self.env,self.colours))
            self.teacher = ll_plan.CEM(self.wm,rng,P=15,n_cand=128,n_iter=5,n_elite=12,
                                      lam=10. if self.game=='lunar' else 3.)
        state, feature = self.read()
        self.true, self.previous_true = np.asarray(true,np.float32), np.asarray(true,np.float32)
        self.state, self.previous_state = state, state.copy()
        self.visual, self.previous_visual = feature, feature.copy()

    def inputs(self):
        return {'state':np.concatenate([self.state,self.previous_state]),
                'visual':np.concatenate([self.visual,self.previous_visual])}

    def label(self):
        action = self.teacher.act(self.true,self.previous_true)
        return np.asarray(action[0] if self.game=='obst' else action,np.float32)

    def step(self, action):
        if self.game == 'obst':
            ret,done=0.,False
            for _ in range(self.C.REPEAT):
                self.obs,r,term,trunc,_=self.env.step(action)
                ret += r+self.C.step_extra(self.env)
                if term or trunc:done=True;break
            true=self.C.rich_state(self.env)
        else:
            true,ret,done=self.L.step(self.env,action)
        self.previous_true,self.true=self.true,np.asarray(true,np.float32)
        self.previous_state,self.previous_visual=self.state,self.visual
        self.state,self.visual=self.read()
        return float(ret),bool(done)

    def success(self, done):
        return None if self.game=='obst' else bool(self.L.success(self.env,done))


class Policy:
    def __init__(self, path, device):
        import torch
        self.torch,self.device=torch,device
        z=torch.load(path,map_location=device,weights_only=False)
        self.mu=torch.as_tensor(z['mean'],device=device)
        self.sd=torch.as_tensor(z['scale'],device=device)
        self.net=network(len(z['mean']),z['action_dim']).to(device)
        self.net.load_state_dict(z['net']);self.net.eval()

    def act(self, x, game):
        with self.torch.no_grad():
            y=self.net((self.torch.as_tensor(x,device=self.device)-self.mu)/self.sd).cpu().numpy()
        low=np.array([-1.,0.,0.]) if game=='obst' else -1.
        return np.clip(y,low,1.).astype(np.float32)


def network(inputs, actions):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(inputs,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,actions))


def collect(env, policies, iteration, index, output, max_dec):
    path=output/f'labels_it{iteration}_ep{index:02d}.npz'
    if path.exists():return
    rng=np.random.default_rng(1000000*env.seed+10000*iteration+index)
    reset_seed=2000000+index
    owner='teacher' if iteration==0 else ['state','visual'][(index+iteration)%2]
    env.reset(reset_seed,False,rng)
    data={'state':[],'visual':[],'a':[],'executed_actions':[]}
    ret,done=0.,False
    for step in range(max_dec):
        x=env.inputs();label=env.label()
        action=label if iteration==0 or rng.random()<.3 else policies[owner].act(x[owner],env.game)
        for key in ['state','visual']:data[key].append(x[key])
        data['a'].append(label);data['executed_actions'].append(action)
        reward,done=env.step(action);ret+=reward
        if done:break
    env.env.close()
    with path.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream,**{k:np.asarray(v,dtype=np.float16 if k=='visual' else np.float32) for k,v in data.items()},
                            reset_seed=reset_seed,iteration=iteration,owner=owner,ret=ret)
    path.with_suffix('.tmp').replace(path)
    print(f'collect it={iteration} ep={index} owner={owner} decisions={step+1} return={ret:.2f}',flush=True)


def train_heads(output, iteration, seed, device, epochs):
    import torch
    files=sorted(p for p in output.glob('labels_it*_ep*.npz') if int(p.stem.split('_')[1][2:])<=iteration)
    # Same episode-level validation split, examples, shuffle and number of
    # optimizer steps for both heads. No held-out control test data is used.
    n_episodes=sum('_it0_' in p.name for p in files)
    # Two fixed holdout resets of opposite parity balance the student that
    # executed each validation rollout. Smoke runs have only two resets.
    held_out={0,1} if n_episodes>=4 else {n_episodes-1}
    validation=[int(p.stem.split('_ep')[1]) in held_out for p in files]
    arrays={k:[] for k in ['state','visual','a']};mask=[]
    for p,val in zip(files,validation):
        with np.load(p) as z:
            for k in arrays:arrays[k].append(z[k].astype(np.float32))
            mask.extend([val]*len(z['a']))
    arrays={k:np.concatenate(v) for k,v in arrays.items()};mask=np.asarray(mask)
    assert mask.any() and (~mask).any()
    target=torch.as_tensor(arrays['a'],device=device);tr=np.flatnonzero(~mask);va=np.flatnonzero(mask)
    fits={}
    for arm in ['state','visual']:
        torch.manual_seed(seed+100*iteration)
        mu=arrays[arm][~mask].mean(0);sd=arrays[arm][~mask].std(0)+1e-6
        x=torch.as_tensor((arrays[arm]-mu)/sd,device=device)
        net=network(x.shape[1],target.shape[1]).to(device)
        fits[arm]={'x':x,'net':net,'opt':torch.optim.Adam(net.parameters(),lr=1e-3),
                   'mean':mu,'scale':sd,'best':float('inf'),'best_epoch':None,'weights':None}
    rng=np.random.default_rng(seed+100*iteration)
    for epoch in range(epochs):
        for batch in np.array_split(rng.permutation(tr),max(1,int(np.ceil(len(tr)/256)))):
            for arm,f in fits.items():
                loss=((f['net'](f['x'][batch])-target[batch])**2).mean()
                assert torch.isfinite(loss), (arm,iteration,epoch,'non-finite training loss')
                f['opt'].zero_grad();loss.backward();f['opt'].step()
        for arm,f in fits.items():
            with torch.no_grad():v=float(((f['net'](f['x'][va])-target[va])**2).mean())
            if v<f['best']:
                f['best'],f['best_epoch']=v,epoch+1
                f['weights']={k:t.detach().cpu().clone() for k,t in f['net'].state_dict().items()}
    for arm,f in fits.items():
        torch.save({'net':f['weights'],'mean':f['mean'],'scale':f['scale'],'action_dim':target.shape[1],
                    'validation_mse':f['best'],'best_epoch':f['best_epoch'],'epochs':epochs,
                    'examples':len(mask),'train_examples':len(tr),'validation_examples':len(va),
                    'label_files':[str(p) for p in files]},output/f'{arm}_it{iteration}.pt')
    print('heads trained',iteration,{k:v['best'] for k,v in fits.items()},flush=True)


def evaluate(env, policy, arm, index, recolour, output, max_dec):
    path=output/f'test_{arm}{"_rc" if recolour else ""}_s{index}.json'
    if path.exists():return
    env.reset(1000000+index,recolour,np.random.default_rng(index))
    ret,done=0.,False
    for step in range(max_dec):
        action=policy.act(env.inputs()[arm],env.game);reward,done=env.step(action);ret+=reward
        if done:break
    success=env.success(done);env.env.close()
    atomic_json(path,{'episodes':[{'seed':1000000+index,'ret':ret,'landed':success,'steps':step+1}],
                      'arm':arm,'recolour':recolour,'training_seed':env.seed})
    print(f'test arm={arm} recolour={recolour} seed={index} return={ret:.2f}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--game',choices=['obst','lunar','reacher','bic'],required=True)
    p.add_argument('--seed',type=int,choices=[0,1,2],default=0)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--train-episodes',type=int,default=20)
    p.add_argument('--iterations',type=int,default=2)
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--test-episodes',type=int,default=None)
    p.add_argument('--max-decisions',type=int,default=None)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    for key in ['DINO_RANDOM_INIT','DINO_FULL_FT','DINO_FROZEN']:
        os.environ.pop(key,None)
    import torch
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    if a.smoke:a.train_episodes,a.iterations,a.epochs,a.test_episodes,a.max_decisions=2,1,2,1,4
    assert a.train_episodes>=2
    a.out.mkdir(parents=True,exist_ok=True)
    env=Environment(a.game,a.seed,a.device);limit=a.max_decisions or env.limit
    ntest=a.test_episodes or (20 if a.game=='obst' else 30)
    protocol={'game':a.game,'training_seed':a.seed,'reader':env.reader_path,
              'reader_file_sha256':env.artifact_hashes,'state_supervised_encoder':True,
              'encoder_frozen_during_dagger':True,'shared_label_dataset':True,
              'heads':'two hidden layers of 128; Adam lr=0.001; batch 256; fixed epochs',
              'training_episodes_per_iteration':a.train_episodes,'additional_iterations':a.iterations,
              'epochs_per_iteration':a.epochs,'teacher_beta':.3,'test_episodes_per_colouring':ntest,
              'max_decisions':limit,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'torch_version':torch.__version__,'smoke_only':a.smoke}
    atomic_json(a.out/'protocol.json',protocol)
    for iteration in range(a.iterations+1):
        policies={} if iteration==0 else {arm:Policy(a.out/f'{arm}_it{iteration-1}.pt',a.device) for arm in ['state','visual']}
        for index in range(a.train_episodes):collect(env,policies,iteration,index,a.out,limit)
        if not all((a.out/f'{arm}_it{iteration}.pt').exists() for arm in ['state','visual']):
            train_heads(a.out,iteration,a.seed,a.device,a.epochs)
    policies={arm:Policy(a.out/f'{arm}_it{a.iterations}.pt',a.device) for arm in ['state','visual']}
    indices=range(10,10+ntest) if a.game=='obst' else range(ntest)
    for arm in ['state','visual']:
        for recolour in [False,True]:
            for index in indices:evaluate(env,policies[arm],arm,index,recolour,a.out,limit)
    atomic_json(a.out/'complete.json',{'complete':True,'smoke_only':a.smoke,'finished_at':time.time()})


if __name__=='__main__':
    main()
