"""Independent tuning evaluations and canonical LunarLander replay.

Selection uses 12 standard-colour validation episodes (reset seeds 1000100..111),
averaged over three training seeds. Test returns are never read by selection.
The existing test JSON is used only to recover each controller's configuration.
Run from the project root; outputs never overwrite historical experiment files.
"""
import argparse
import concurrent.futures
import glob
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = Path('results/revision20261215')


def run(command, destination, expected):
    destination = Path(destination)
    if destination.exists():
        record = json.loads(destination.read_text())
        if len(record.get('episodes', [])) == expected:
            print('verified existing', destination, flush=True)
            return
    destination.parent.mkdir(parents=True, exist_ok=True)
    log = destination.with_suffix('.log')
    with log.open('w') as stream:
        subprocess.run(command + ['--out', str(destination)], stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    record = json.loads(destination.read_text())
    assert len(record['episodes']) == expected, destination
    print('completed', destination, flush=True)


def template(game, row, seed):
    import paper_v4 as P
    directory, name, _ = P.seed_files(game, row, '')[seed]
    paths = sorted(glob.glob(f'{directory}/{name}_s*.json'))
    if not paths:
        raise FileNotFoundError((directory, name))
    return json.loads(Path(paths[0]).read_text())['args']


def validate(game, seed):
    for row in ['planner_vlm', 'student_vlm']:
        a = template(game, row, seed)
        if game == 'obst':
            command = [sys.executable, str(ROOT/'code/mpc_drive.py'),
                       '--seed_offset', '1000100', '--quiet']
            keys = ['controller', 'policy', 'encoder', 'states', 'P', 'n_cand',
                    'n_iter', 'n_elite', 'T', 'n_pool_eps', 'prior_k',
                    'pessimism', 'reward', 'wm_seed']
        else:
            command = [sys.executable, str(ROOT/'lunar/ll_plan.py'), 'drive',
                       '--seed0', '1000100', '--threads', '1']
            keys = ['controller', 'wm', 'state', 'policy', 'P', 'n_cand',
                    'n_iter', 'n_elite', 'lam', 'fuse', 'max_dec']
        for key in keys:
            if a.get(key) is not None:
                command += ['--'+key, str(a[key])]
        # The obsolete dynamics option in policy test records is unused; the
        # supported MLP remains the default for planning.
        command += ['--seeds'] + [str(k) for k in range(12)]
        run(command, OUT/f'validation/{game}_{row}_seed{seed}.json', 12)


def replay(workers):
    jobs = []
    for mode in ['', '_rc']:
        for k in range(30):
            command = [sys.executable, str(ROOT/'lunar/ll_plan.py'), 'drive',
                       '--controller', 'planner', '--wm', 'results/lunar/wm_mlp_v2.pt',
                       '--state', 'reader:results/lunar/readers/vlm2', '--P', '15',
                       '--n_cand', '128', '--lam', '10', '--threads', '1', '--seeds', str(k)]
            if mode:
                command.append('--recolour')
            jobs.append((command, OUT/f'lunar_replay/planner_vlm{mode}_s{k}.json', 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda args: run(*args), jobs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=['validation', 'lunar-replay'])
    p.add_argument('--game', choices=['obst','lunar','reacher','bic'])
    p.add_argument('--seed', type=int, choices=[0,1,2])
    p.add_argument('--workers', type=int, default=3)
    a = p.parse_args()
    if a.task == 'validation':
        assert a.game is not None and a.seed is not None
        if a.game == 'obst':
            os.environ['CR_OBST'] = '1'
        else:
            os.environ['GAME'] = {'lunar':'ll_common','reacher':'rc_common','bic':'bic_common'}[a.game]
        validate(a.game, a.seed)
    else:
        os.environ['GAME'] = 'll_common'
        replay(a.workers)


if __name__ == '__main__':
    main()
