"""Strict, validation-only controller selection and paired-bottleneck summaries.

Incomplete runs fail; no partial-seed aggregation or smoke results are accepted.
Controller selection reads only validation JSON, never the reported test results.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path('results/revision20261215')
GAMES=['obst','lunar','reacher','bic']


def selection():
    result={'criterion':'Mean validation environment return over 12 standard-colour resets and 3 training seeds.',
            'test_results_used':False,'tasks':{}}
    for game in GAMES:
        arms={}
        for arm in ['planner_vlm','student_vlm']:
            means=[]
            for seed in range(3):
                p=ROOT/f'validation/{game}_{arm}_seed{seed}.json'
                d=json.loads(p.read_text());episodes=d['episodes']
                assert len(episodes)==12
                assert sorted(e['seed'] for e in episodes)==list(range(1000100,1000112))
                means.append(float(np.mean([e['ret'] for e in episodes])))
            arms[arm]={'mean':float(np.mean(means)),'population_sd':float(np.std(means)),
                       'training_seed_means':means}
        chosen='planner_vlm' if arms['planner_vlm']['mean']>=arms['student_vlm']['mean'] else 'student_vlm'
        result['tasks'][game]={'candidates':arms,'selected':chosen}
    path=ROOT/'controller_selection.json';path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


def bottleneck():
    result={'state_supervised_shared_encoder':True,'encoder_frozen_during_dagger':True,'tasks':{}}
    for game in GAMES:
        arms={}
        for arm in ['state','visual']:
            arms[arm]={}
            for mode in ['','_rc']:
                returns,success=[],[]
                for seed in range(3):
                    root=ROOT/f'bottleneck/{game}/seed{seed}'
                    protocol=json.loads((root/'protocol.json').read_text())
                    complete=json.loads((root/'complete.json').read_text())
                    assert complete['complete'] and not complete['smoke_only']
                    assert not protocol['smoke_only'] and protocol['training_seed']==seed
                    n=20 if game=='obst' else 30
                    indices=range(10,30) if game=='obst' else range(30)
                    episodes=[]
                    for k in indices:
                        d=json.loads((root/f'test_{arm}{mode}_s{k}.json').read_text())
                        assert d['arm']==arm and d['training_seed']==seed
                        assert len(d['episodes'])==1 and d['episodes'][0]['seed']==1000000+k
                        episodes.extend(d['episodes'])
                    assert len(episodes)==n
                    returns.append(float(np.mean([e['ret'] for e in episodes])))
                    if game!='obst':success.append(float(np.mean([e['landed'] for e in episodes]))*100)
                arms[arm]['unseen' if mode else 'standard']={
                    'return_seed_means':returns,'return_mean':float(np.mean(returns)),
                    'return_population_sd':float(np.std(returns)),
                    'success_seed_percentages':success,
                    'success_mean':float(np.mean(success)) if success else None,
                    'success_population_sd':float(np.std(success)) if success else None}
        result['tasks'][game]=arms
    path=ROOT/'bottleneck_summary.json';path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


def replay():
    result={'task':'lunar','fresh_evaluation':{},'historical_comparison':{},'interpretation':'A discrepancy is an observed replication outcome, not a failed or omitted result.'}
    for mode in ['','_rc']:
        fresh=[];old=[]
        for k in range(30):
            a=json.loads((ROOT/f'lunar_replay/planner_vlm{mode}_s{k}.json').read_text())['episodes']
            b=json.loads(Path(f'results/lunar/fix/main/planner_vlm2{mode}_s{k}.json').read_text())['episodes']
            assert len(a)==len(b)==1 and a[0]['seed']==b[0]['seed']==1000000+k
            fresh+=a;old+=b
        key='unseen' if mode else 'standard'
        result['fresh_evaluation'][key]={'mean_return':float(np.mean([e['ret'] for e in fresh])),
            'landed_percentage':float(np.mean([e['landed'] for e in fresh]))*100,'episodes':30}
        result['historical_comparison'][key]={
            'return_abs_differences':[abs(a['ret']-b['ret']) for a,b in zip(fresh,old)],
            'landing_disagreements':sum(a['landed']!=b['landed'] for a,b in zip(fresh,old)),
            'all_returns_within_1e_6':all(abs(a['ret']-b['ret'])<=1e-6 for a,b in zip(fresh,old))}
    path=ROOT/'lunar_replay_summary.json';path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['selection','bottleneck','replay']);a=p.parse_args()
    {'selection':selection,'bottleneck':bottleneck,'replay':replay}[a.task]()
