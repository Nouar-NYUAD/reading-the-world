"""Offline state-probe episodes and render-only intervention windows.

Logged actions are retained at native Dreamer timing. Ball-in-Cup is replayed
at action repeat 1 rather than treating four-step reader observations as
consecutive Dreamer observations. No actions, rewards or state labels enter the
frozen image encoder except the actual previous action required by the RSSM.
"""
import argparse
from collections import deque
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

SOURCE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(SOURCE/'code'),str(SOURCE/'lunar')]


def small(frame):
    return np.asarray(Image.fromarray(np.asarray(frame,np.uint8)).resize((64,64),Image.Resampling.BILINEAR))


def save(path,**items):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**items);tmp.replace(path)


def previous(actions):
    return np.concatenate([np.zeros((1,2),np.float32),np.asarray(actions,np.float32)])


def projected_car_actions(actions):
    a=np.asarray(actions,np.float32)
    return np.clip(np.stack([a[:,0],a[:,1]-a[:,2]],-1),-1,1)


def car_episode(path,recolour=False,limit=0):
    """Execute native 2-D controls and recompute every image/state label."""
    import common as C
    original=np.load(path)['actions'];actions=projected_car_actions(original)
    if limit:actions=actions[:limit]
    seed=6000000+int(path.stem[3:]);env=C.make_env();obs=C.reset_track(env,seed,recolour=recolour)
    for _ in range(C.SKIP_START):obs,*_=env.step(np.zeros(3,np.float32))
    images=[small(obs)];states=[C.rich_state(env)];executed=[]
    for action in actions:
        done=False
        for _ in range(C.REPEAT):
            obs,_,te,tr,_=env.step(C.to_env_action(action));C.step_extra(env);done|=te or tr
            if done:break
        executed.append(action);images.append(small(obs));states.append(C.rich_state(env))
        if done:break
    env.close()
    return dict(images=np.asarray(images),states=np.asarray(states),previous_actions=previous(executed),
                indices=np.arange(len(images)),source=str(path),reset_seed=seed,
                action_protocol='logged steer and gas-minus-brake projected to native 2-D; observations and labels regenerated')


def game_episode(path,game,colours=False,limit=0):
    z=np.load(path);A=z['actions'];S=z['states']
    if limit:A=A[:limit]
    seed=int(z['seed'])
    if game!='bic':
        # Existing reader frames have exactly the native Dreamer decision rate.
        return dict(images=np.stack([small(f) for f in z['frames'][:len(A)+1]]),
            previous_actions=previous(A),states=S[:len(A)+1],
            indices=np.arange(len(A)+1),source=str(path),reset_seed=seed)
    import bic_common as B
    env=B.make_env();env.reset(seed=seed)
    B._scene_colours(env,B.recolour_colours(seed) if colours else None)
    frames=[];states=[];acts=[];indices=[]
    for t in range(len(A)+1):
        assert np.max(np.abs(env.state()-S[t]))<1e-3, ('BIC replay mismatch',path,t)
        indices.append(len(frames));frames.append(env.physics.render(64,64,camera_id=0));states.append(env.state())
        if t==len(A):break
        for k in range(4):
            env.env.step(A[t]);acts.append(A[t])
            if k<3:frames.append(env.physics.render(64,64,camera_id=0));states.append(env.state())
    env.close()
    assert len(frames)==len(acts)+1
    return dict(images=np.asarray(frames),states=np.asarray(states),previous_actions=previous(acts),
                indices=np.asarray(indices),source=str(path),reset_seed=seed)


def game_interventions(path,game,per_ep,rng,limit=0):
    import cf_reader as CF
    L,G=CF.L,CF.G
    z=np.load(path);A=z['actions'];S=z['states'];seed=int(z['seed'])
    if limit:A=A[:limit]
    # The same eligibility, offsets and intervention classes as the paper.
    cand=[t for t in range(4,len(A)) if all(G.eligible(S[t-j]) for j in [0,2,4])]
    picks=sorted(rng.permutation(cand)[:per_ep].tolist());plans={}
    for i,t in enumerate(picks):
        kind=G.kinds[i%len(G.kinds)];delta=G.draw(kind,rng,S[t])
        if delta is not None:plans[t]=(kind,delta)
    env=L.make_env();state,_=env.reset(seed=seed)
    native=4 if game=='bic' else 1
    images=[];states=[];acts=[];indices=[];fa={t:[] for t in plans};fb={t:[] for t in plans};sb={}
    for t in range(len(A)+1):
        assert np.max(np.abs(np.asarray(state)-S[t]))<1e-3, ('Replay mismatch',path,t)
        indices.append(len(images))
        # In BIC every control step is rendered for its native repeat-1 RSSM.
        for k in range(native if t<len(A) else 1):
            now=np.asarray(env.state() if game=='bic' else state,np.float32)
            render=(lambda:env.physics.render(64,64,camera_id=0)) if game=='bic' else (lambda:small(L.frame(env)))
            base=G.pure(env,render)
            for target,(kind,delta) in plans.items():
                native_index=t*native+k
                if (target-4)*native<=native_index<=target*native:
                    undo,changed=G.apply(env,kind,delta,now)
                    moved=G.pure(env,render);undo()
                    fa[target].append(base);fb[target].append(moved)
                    if native_index==target*native:sb[target]=np.asarray(changed,np.float32)
            normal=render();assert np.array_equal(base,normal),'Render-only intervention was not restored'
            images.append(normal);states.append(now)
            if t<len(A):
                if game=='bic':env.env.step(A[t]);state=env.state()
                else:state,_,_=L.step(env,A[t])
                acts.append(A[t])
    env.close()
    pair_t=sorted(t for t in plans if t in sb)
    record=dict(images=np.asarray(images),states=np.asarray(states),previous_actions=previous(acts),
        indices=np.asarray(indices),source=str(path),reset_seed=seed,
        pair_start=np.asarray([(t-4)*native for t in pair_t]),
        pair_end=np.asarray([t*native for t in pair_t]),
        pair_factual=np.asarray([fa[t] for t in pair_t],np.uint8),
        pair_changed=np.asarray([fb[t] for t in pair_t],np.uint8),
        pair_before=np.asarray([S[t] for t in pair_t],np.float32),
        pair_after=np.asarray([sb[t] for t in pair_t],np.float32),
        pair_kind=np.asarray([plans[t][0] for t in pair_t]))
    if pair_t:
        assert record['pair_factual'].shape[1]==4*native+1
    return record


def car_intervention(seed,limit):
    import common as C
    import obstacles
    from cf_reader_obst import mirrored
    env=C.make_env();obs=C.reset_track(env,seed)
    for _ in range(C.SKIP_START):obs,*_=env.step(np.zeros(3,np.float32))
    driver=obstacles.AvoidDriver(np.random.default_rng(seed),env)
    frames=[];states=[];acts=[];FA=[];FB=[];SA=[];SB=[];starts=[];ends=[]
    ha=deque(maxlen=5);hb=deque(maxlen=5)
    for t in range(limit):
        moved,changed=mirrored(env);factual=env.unwrapped._render('state_pixels');state=C.rich_state(env)
        fa,fb=small(factual),small(moved);ha.append(fa);hb.append(fb)
        frames.append(fa);states.append(state)
        if len(ha)==5 and state[9]<29 and changed[9]<29:
            FA.append(np.asarray(ha));FB.append(np.asarray(hb));SA.append(state);SB.append(changed)
            starts.append(t-4);ends.append(t)
        if t==limit-1:break
        action=projected_car_actions(np.asarray([driver()]))[0];acts.append(action)
        done=False
        for _ in range(C.REPEAT):
            obs,_,te,tr,_=env.step(C.to_env_action(action));C.step_extra(env);done|=te or tr
            if done:break
        if done:
            # The terminal image is unnecessary for the probe; align lengths.
            acts.pop();break
    env.close()
    return dict(images=np.asarray(frames),states=np.asarray(states),
        previous_actions=previous(acts),indices=np.arange(len(frames)),
        source='same pursuit protocol as cf_reader_obst.paired_frames',reset_seed=seed,
        pair_start=np.asarray(starts),pair_end=np.asarray(ends),pair_factual=np.asarray(FA,np.uint8),
        pair_changed=np.asarray(FB,np.uint8),pair_before=np.asarray(SA),pair_after=np.asarray(SB),
        pair_kind=np.asarray(['block_mirror']*len(SA)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--game',required=True,choices=['obst','lunar','reacher','bic'])
    p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'completed.json').exists():return
    if a.game=='obst':os.environ['CR_OBST']='1'
    else:os.environ['GAME']={'lunar':'ll_common','reacher':'rc_common','bic':'bic_common'}[a.game]
    manifest=[];rng=np.random.default_rng(0)
    if a.game=='obst':
        paths=sorted(Path('data/rollouts_obst').glob('ep_*.npz'))
        training=paths[:270];validation=paths[270:]
        assert len(training)>=(2 if a.smoke else 48) and len(validation)>=(2 if a.smoke else 16)
        tests=validation[8:16] if not a.smoke else validation[1:2]
        groups={'train':sorted(rng.choice(training,min(2 if a.smoke else 48,len(training)),replace=False)),
                'val':validation[:1 if a.smoke else 8],'std':tests[:1 if a.smoke else 8],
                'rc':tests[:1 if a.smoke else 8]}
        # Historical 3-D controls may press gas and brake together. Re-execute
        # projected native controls and regenerate labels rather than inventing
        # a 2-D history for images produced by different physical actions.
        for split,group in groups.items():
            for i,path in enumerate(group):
                record=car_episode(path,recolour=split=='rc',limit=100 if a.smoke else 0)
                save(out/split/f'ep_{i:04}.npz',**record);manifest.append({'split':split,'source':str(path),'frames':len(record['images'])})
        for k in range(1 if a.smoke else 20):
            record=car_intervention(1000010+k,100 if a.smoke else 237)
            save(out/'cf'/f'ep_{k:04}.npz',**record)
    else:
        paths=sorted(Path(f'data/{a.game}/train').glob('ep_*.npz'))
        tests=sorted(Path(f'data/{a.game}/val_rc').glob('ep_*.npz'))
        groups={'train':sorted(rng.choice(paths[:-30],min(2 if a.smoke else 48,len(paths)-30),replace=False)),
                'val':paths[-30:][:1 if a.smoke else 8],'std':tests[:1 if a.smoke else 8],
                'rc':tests[:1 if a.smoke else 8]}
        for split,group in groups.items():
            for i,path in enumerate(group):
                record=game_episode(path,a.game,colours=split=='rc',limit=8 if a.smoke else 0)
                if a.game!='bic' and split in ['std','rc']:
                    # Rebuild both colourings at the same reset/actions. val_rc
                    # contains one colouring only, which must not stand for both.
                    L=importlib.import_module(os.environ['GAME']);env=L.make_env();env.reset(seed=int(record['reset_seed']))
                    cols=L.recolour_colours(int(record['reset_seed'])) if split=='rc' else None
                    frames=[small(L.frame(env,cols))]
                    for j,action in enumerate(record['previous_actions'][1:]):
                        state,_,_=L.step(env,action)
                        assert np.max(np.abs(state-record['states'][j+1]))<1e-3,('Replay mismatch',path,j)
                        frames.append(small(L.frame(env,cols)))
                    env.close();record['images']=np.asarray(frames)
                save(out/split/f'ep_{i:04}.npz',**record);manifest.append({'split':split,'source':str(path),'frames':len(record['images'])})
                print('saved',a.game,split,i,flush=True)
        cf_rng=np.random.default_rng(0)
        for i,path in enumerate(tests[:1 if a.smoke else None]):
            record=game_interventions(path,a.game,2 if a.smoke else 20,cf_rng,8 if a.smoke else 0)
            save(out/'cf'/f'ep_{i:04}.npz',**record);print('interventions',a.game,i,len(record['pair_end']),flush=True)
    pair_count=sum(len(np.load(p)['pair_end']) for p in (out/'cf').glob('*.npz'))
    assert pair_count>0,'No eligible intervention examples'
    if not a.smoke and a.game!='obst':
        reference=np.load(f'results/counterfactual/reader_{a.game}.npz')
        pairs=[np.load(p) for p in sorted((out/'cf').glob('*.npz'))]
        assert np.allclose(np.concatenate([z['pair_before'] for z in pairs]),reference['SA'],atol=1e-3)
        assert np.allclose(np.concatenate([z['pair_after'] for z in pairs]),reference['SB'],atol=1e-3)
        assert np.array_equal(np.concatenate([z['pair_kind'] for z in pairs]),reference['K'])
    result={'game':a.game,'smoke':a.smoke,'episodes':manifest,'intervention_pairs':pair_count,
        'native_action_repeat':1 if a.game=='bic' else {'obst':4,'lunar':2,'reacher':1}[a.game],
        'pair_protocol':'Same render-only changes as the paper, shown at every native observation over t-4..t, with a shared factual RSSM prefix before that window.'}
    result['state_names']=(importlib.import_module('common').RICH_NAMES if a.game=='obst'
                           else importlib.import_module(os.environ['GAME']).STATE_NAMES)
    if a.game!='obst':
        result['counterfactual_sd']=np.load(f'results/counterfactual/reader_{a.game}.npz')['sd'].tolist()
        result['exact_original_intervention_pairs_verified']=not a.smoke
    else:
        before=np.concatenate([np.load(p)['pair_before'] for p in sorted((out/'cf').glob('*.npz'))])
        result['counterfactual_sd']=(before.std(0)+1e-6).tolist()
    for std,rc in zip(sorted((out/'std').glob('*.npz')),sorted((out/'rc').glob('*.npz'))):
        sa=np.load(std);sb=np.load(rc)
        assert np.array_equal(sa['previous_actions'],sb['previous_actions'])
        assert np.allclose(sa['states'],sb['states'],atol=1e-3),'Colour change affected paired physical trajectory'
    (out/'completed.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
