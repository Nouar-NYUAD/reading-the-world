"""Small real-data training and live planner checks before full ResNet runs."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=Path('results/resnet18_controls/integration')


def run(command,log,env):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w') as stream:
        subprocess.run([str(x) for x in command],env=env,stdout=stream,
                       stderr=subprocess.STDOUT,check=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    checks=[]
    for game in ['obst','lunar','reacher','bic']:
        data=OUT/game/'data';data.mkdir(parents=True,exist_ok=True)
        env=os.environ.copy()
        if game=='obst':
            env['CR_OBST']='1'
            labels=np.load('data/states_truerich_obst.npz')
            states=np.split(labels['z'],np.cumsum(labels['n_act']+1)[:-1])
            kept=[];lengths=[]
            for i,path in enumerate(sorted(Path('data/rollouts_obst').glob('ep_*.npz'))[:3]):
                frames=np.load(path)['frames96'][:64]
                np.savez_compressed(data/f'ep_{i:04}.npz',frames96=frames)
                kept.append(states[i][:len(frames)]);lengths.append(len(frames)-1)
            np.savez(data/'labels.npz',z=np.concatenate(kept),n_act=np.asarray(lengths))
        else:
            env['GAME']={'lunar':'ll_common','reacher':'rc_common','bic':'bic_common'}[game]
            for i,path in enumerate(sorted(Path(f'data/{game}/train').glob('ep_*.npz'))[:6]):
                source=np.load(path)
                np.savez_compressed(data/f'ep_{i:04}.npz',**{k:source[k] for k in source.files})
        for init in ['scratch','imagenet']:
            env['RESNET_INIT']=init;reader=OUT/game/init/'reader'
            common=['--arch','resnet','--seed',0,'--batch',8,'--max_steps',4,'--out',reader]
            if game=='obst':
                command=[sys.executable,ROOT/'code/vlm_finetune.py',*common,
                    '--rollouts',data,'--labels',data/'labels.npz','--n_train_eps',2,
                    '--target','sincos','--size',224,'--loss','huber','--sched','onecycle',
                    '--epochs',2,'--p_rc',.5,'--p_noise',.3,'--lr',.0001,'--clip',1]
            else:
                command=[sys.executable,ROOT/'lunar/ll_reader.py',*common,
                    '--data',data,'--n_val_eps',2,'--nf',3,'--gap',2,'--epochs',2,
                    '--p_rc',.5,'--lr',.0001,'--clip',1]
            run(command,OUT/game/init/'training.log',env)
            assert json.loads((reader/'resnet.json').read_text())['initialization']==init
            for recolour in [False,True]:
                dest=OUT/game/init/f'planner_{"rc" if recolour else "std"}.json'
                if game=='obst':
                    cmd=[sys.executable,ROOT/'code/mpc_drive.py','--encoder',f'resnetstate:{reader}',
                        '--states','data/states_truerich_obst.npz','--dynamics','mlp','--wm_seed',0,
                        '--n_pool_eps',3,'--T',4,'--P',2,'--n_cand',8,'--n_iter',2,
                        '--n_elite',2,'--pessimism',3,'--seeds',10,'--quiet']
                else:
                    wm='results/lunar/wm_mlp_v2.pt' if game=='lunar' else f'results/{game}/wm_mlp.pt'
                    cmd=[sys.executable,ROOT/'lunar/ll_plan.py','drive','--controller','planner',
                        '--wm',wm,'--state',f'reader:{reader}','--max_dec',4,'--P',2,
                        '--n_cand',8,'--n_iter',2,'--n_elite',2,'--seeds',0,'--threads',1]
                cmd+=['--out',dest]
                if recolour:cmd+=['--recolour']
                run(cmd,dest.with_suffix('.log'),env)
                record=json.loads(dest.read_text());assert len(record['episodes'])==1
                assert np.isfinite(record['episodes'][0]['ret'])
            checks.append({'game':game,'initialization':init,'real_training_steps':4,
                           'checkpoint_loaded_by_planner':True,'both_colourings_executed':True})
            print('passed',game,init,flush=True)
    (OUT/'verified.json').write_text(json.dumps({'checks':checks,'scientific_results':False},indent=2)+'\n')


if __name__=='__main__':main()
