"""Matched ResNet-18 initialization controls; run from the project root.

Seed-0 validation R2 selects one of three equally budgeted learning rates for
each initialization and task. The selected seed-0 checkpoint is reused. Seeds
1 and 2 use the selected recipe; test outcomes never enter selection.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parents[1]
BASE = Path('results/resnet18_controls')
LR_GRID = [1e-4, 3e-4, 1e-3]
MODULES = {'lunar':'ll_common','reacher':'rc_common','bic':'bic_common'}


def execute(command, log, expected=None):
    log = Path(log); log.parent.mkdir(parents=True, exist_ok=True)
    if expected is not None and Path(expected).exists():
        return
    with log.open('w') as stream:
        log.with_suffix('.command.json').write_text(json.dumps({
            'argv':[str(x) for x in command], 'initialization':os.environ.get('RESNET_INIT'),
            'working_directory':str(Path.cwd())},indent=2)+'\n')
        subprocess.run([str(x) for x in command], stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    if expected is not None:
        assert Path(expected).exists(), expected


def train(game, init, seed, lr, directory):
    command = [sys.executable]
    if game == 'obst':
        command += [SOURCE/'code/vlm_finetune.py','--arch','resnet','--size','224',
            '--target','sincos','--loss','huber','--lr',lr,'--lr_head',1e-3,
            '--clip',1.,'--sched','onecycle','--p_rc',.5,'--p_noise',.3,
            '--w_grass',3,'--n_train_eps',270,'--epochs',4,'--batch',32,
            '--rollouts','data/rollouts_obst','--labels','data/states_truerich_obst.npz']
    else:
        data = 'data/lunar/train,data/lunar/extra' if game=='lunar' else f'data/{game}/train'
        command += [SOURCE/'lunar/ll_reader.py','--arch','resnet','--data',data,
            '--nf',3,'--gap',2,'--p_rc',.5,'--epochs',4 if game=='reacher' else 2,
            '--lr',lr,'--lr_head',1e-3,'--clip',1.,'--batch',32]
    # Deliberately omit held-out recolour and downstream test evaluations here.
    command += ['--seed',seed,'--out',directory]
    execute(command, directory/'training.log', directory/'metrics.json')
    meta = json.loads((directory/'resnet.json').read_text())
    assert meta['initialization']==init and meta['size_per_frame']==224


def evaluations(game, init, seed, reader, workers):
    out = BASE/game/init/f'seed{seed}'
    work=[]
    for recolour in [False,True]:
        for k in (range(10,30) if game=='obst' else range(30)):
            dest=out/f'planner{"_rc" if recolour else ""}_s{k}.json'
            if game=='obst':
                cmd=[sys.executable,SOURCE/'code/mpc_drive.py','--encoder',f'resnetstate:{reader}',
                    '--states','data/states_truerich_obst.npz','--dynamics','mlp',
                    '--wm_seed',seed,'--pessimism',3,'--n_pool_eps',300,'--P',15,'--quiet']
            else:
                wm=(f'results/{game}/wm_seed{seed}.pt' if seed else
                    'results/lunar/wm_mlp_v2.pt' if game=='lunar' else f'results/{game}/wm_mlp.pt')
                cmd=[sys.executable,SOURCE/'lunar/ll_plan.py','drive','--controller','planner',
                    '--wm',wm,'--state',f'reader:{reader}','--P',15,'--n_cand',128,
                    '--lam',10 if game=='lunar' else 3,'--threads',1]
            cmd += ['--seeds',k,'--out',dest]
            if recolour: cmd += ['--recolour']
            work.append((cmd,dest.with_suffix('.log'),dest))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda args:execute(*args),work))
    for _,_,dest in work:
        assert len(json.loads(dest.read_text())['episodes'])==1, dest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--game',required=True,choices=['obst','lunar','reacher','bic'])
    p.add_argument('--initialization',required=True,choices=['scratch','imagenet'])
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    os.environ['RESNET_INIT']=a.initialization
    if a.game=='obst': os.environ['CR_OBST']='1'
    else: os.environ['GAME']=MODULES[a.game]
    base=BASE/a.game/a.initialization; candidates=[]
    for lr in LR_GRID:
        directory=base/'tuning'/f'lr{lr:g}_seed0'
        train(a.game,a.initialization,0,lr,directory)
        metrics=json.loads((directory/'metrics.json').read_text())
        r2={k:v for k,v in metrics['val_onroad_r2' if a.game=='obst' else 'val_r2'].items()
            if k!='on_grass'}
        score=float(np.nanmean(list(r2.values())))
        assert np.isfinite(score), (directory,r2)
        candidates.append({'lr':lr,'validation_mean_r2':score,'reader':str(directory)})
    best=max(candidates,key=lambda item:item['validation_mean_r2'])
    selection={'criterion':'seed-0 mean held-out training-colour R2; CarRacing on-road frames',
        'candidates':candidates,'chosen':best,'test_results_used':False}
    (base/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    print(json.dumps(selection),flush=True)
    for seed in [0,1,2]:
        directory=Path(best['reader']) if seed==0 else base/f'seed{seed}'/'reader'
        if seed: train(a.game,a.initialization,seed,best['lr'],directory)
        evaluations(a.game,a.initialization,seed,directory,a.workers)
    (base/'completed.json').write_text(json.dumps({'seeds':[0,1,2],
        'initialization':a.initialization,'game':a.game,'selection':selection},indent=2)+'\n')


if __name__=='__main__': main()
