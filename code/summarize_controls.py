"""Summarize completed three-seed controls; incomplete outputs are rejected."""
import argparse
import json
from pathlib import Path

import numpy as np


def stats(values):
    finite=[float(x) for x in values if x is not None and np.isfinite(x)]
    return {'per_seed':values,'mean':float(np.mean(finite)) if finite else None,
            'population_sd':float(np.std(finite)) if finite else None,'n_defined':len(finite)}


def resnet():
    base=Path('results/resnet18_controls');result={}
    for game in ['obst','lunar','reacher','bic']:
        for init in ['scratch','imagenet']:
            path=base/game/init;complete=json.loads((path/'completed.json').read_text())
            assert complete['seeds']==[0,1,2]
            row={'selection':json.loads((path/'selection.json').read_text()),'scores':{}}
            for mode in ['std','rc']:
                returns=[];success=[]
                for seed in [0,1,2]:
                    episodes=[]
                    for k in (range(10,30) if game=='obst' else range(30)):
                        suffix='_rc' if mode=='rc' else ''
                        record=json.loads((path/f'seed{seed}'/f'planner{suffix}_s{k}.json').read_text())
                        assert len(record['episodes'])==1;episodes+=record['episodes']
                    returns.append(float(np.mean([e['ret'] for e in episodes])))
                    if game in ['lunar','reacher']:success.append(100*float(np.mean([bool(e['landed']) for e in episodes])))
                row['scores'][mode]={'return':stats(returns)}
                if success:row['scores'][mode]['success_percent']=stats(success)
            result[game+'/'+init]=row
    return result


def dreamer():
    base=Path('results/dreamer_latent_probes');result={}
    for game in ['obst','lunar','reacher','bic']:
        for aug in [0,1]:
            records=[json.loads((base/game/f'aug{aug}'/f'seed{s}'/'metrics.json').read_text()) for s in [0,1,2]]
            for seed,record in enumerate(records):
                assert record['provenance']['training_seed']==seed
                assert record['provenance']['frozen_parameters_verified']
                assert not record['provenance']['smoke']
            row={'mean_state_r2':{},'state_r2':{},'individual_metrics':[str(base/game/f'aug{aug}'/f'seed{s}'/'metrics.json') for s in [0,1,2]]}
            for mode in ['std','rc']:
                row['mean_state_r2'][mode]=stats([r['scores'][mode]['mean_r2'] for r in records])
                row['state_r2'][mode]={name:stats([r['scores'][mode]['r2'][name] for r in records]) for name in records[0]['provenance']['state_names']}
            result[game+'/aug'+str(aug)]=row
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['resnet','dreamer'],required=True);p.add_argument('--out',required=True);a=p.parse_args()
    rows=resnet() if a.kind=='resnet' else dreamer()
    record={'kind':a.kind,'seeds':[0,1,2],'aggregation':'mean and population standard deviation; descriptive, no significance claim','rows':rows}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print('Verified all three seeds in',len(rows),'rows; wrote',out)


if __name__=='__main__':main()
