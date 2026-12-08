
"""Hyperparameter search for training augmentations under adversarial training.

Tests the tuning-asymmetry hypothesis: IDBH beats AutoAugment because IDBH's
settings were tuned for AT, not because of its pipeline design. IDBH is kept at
the authors' published (already AT-tuned) settings; AutoAugment gets a TPE
search over 4 hardness knobs on a held-out 45k/5k split of the CIFAR-10
training set. The test set is never touched.

Usage (safe to kill and re-run, it resumes):
    python hyperopt_search.py --method autoaugment --max-evals 20 --epochs 30
    python hyperopt_search.py --method idbh --max-evals 1 --epochs 30   # IDBH default, same yardstick
    python hyperopt_search.py --method autoaugment --max-evals 2 --epochs 2 --smoke   # pipeline check

Trial 1 of every search is the method's published default, so the untuned
baseline is measured under the same proxy protocol as the tuned trials.
Objective = FINAL-epoch validation PGD accuracy (not best epoch), since the
paper's claim is about robustness at the end of training.
"""
import argparse
import csv
import json
import pickle
import subprocess
import sys
from pathlib import Path

from functools import partial

import numpy as np
from hyperopt import fmin, tpe, hp, STATUS_OK, STATUS_FAIL, JOB_STATE_NEW
from hyperopt.fmin import generate_trials_to_calculate
from hyperopt.exceptions import AllTrialsFailed

sys.path.insert(0, str(Path(__file__).parent))
from src.data.tunable import DEFAULTS  # noqa: E402

SPACES = {
    'idbh': {
        'crop_max': hp.quniform('crop_max', 1, 16, 1),   # CropShift strength upper bound
        'erase_p': hp.uniform('erase_p', 0.0, 1.0),       # RandomErasing probability
    },
    'autoaugment': {  # 4 knobs: {geometric, appearance} x {probability, magnitude}
        'geo_prob': hp.uniform('geo_prob', 0.0, 1.5),
        'geo_mag': hp.uniform('geo_mag', 0.0, 1.5),
        'app_prob': hp.uniform('app_prob', 0.0, 1.5),
        'app_mag': hp.uniform('app_mag', 0.0, 1.5),
    },
    'trivialaugment': {
        'p': hp.uniform('p', 0.0, 1.0),
        'mag_scale': hp.uniform('mag_scale', 0.0, 1.5),
    },
    'cutout': {
        'p': hp.uniform('p', 0.0, 1.0),
        'size': hp.quniform('size', 4, 24, 2),
    },
}
INT_PARAMS = {'crop_max', 'size'}

ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True, choices=list(SPACES))
ap.add_argument('--max-evals', type=int, default=20,
                help='total trials incl. the default-params trial. '
                     '--max-evals 1 runs only the published default (e.g. the IDBH reference)')
ap.add_argument('--epochs', type=int, default=30)
ap.add_argument('--seed', type=int, default=0, help='training seed (same for every trial)')
ap.add_argument('--arch', default='paresnet')
ap.add_argument('--depth', default='18')
ap.add_argument('--smoke', action='store_true',
                help='pipeline check on a tiny subset (256 imgs); writes to results/hyperopt_smoke/')
ap.add_argument('--n-startup', type=int, default=5,
                help='random trials before TPE starts modelling (hyperopt default is 20, '
                     'which would make a 15-trial search pure random search)')
cli = ap.parse_args()

out_dir = Path('results/hyperopt_smoke' if cli.smoke else 'results/hyperopt') / (
    f'{cli.method}_{cli.arch}{cli.depth}_e{cli.epochs}_seed{cli.seed}_startup{cli.n_startup}_v1'
)
out_dir.mkdir(parents=True, exist_ok=True)
csv_path = out_dir / 'trials.csv'
pkl_path = out_dir / 'trials.pkl'
anneal = [str(int(cli.epochs * 0.5)), str(int(cli.epochs * 0.75))]  # paper: 100/150 of 200


def clean(params):
    return {k: (int(round(v)) if k in INT_PARAMS else float(v)) for k, v in params.items()}


def objective(params):
    params = clean(params)
    global trial_counter, consecutive_fails
    trial_counter += 1
    trial = trial_counter
    log_path = out_dir / f'trial_{trial}.log'
    metrics_path = out_dir / f'trial_{trial}.metrics.jsonl'
    metrics_path.unlink(missing_ok=True)  # stale file from an interrupted run

    print(f'\n[{cli.method}] trial {trial}: {params}', flush=True)
    cmd = [
        sys.executable, '-u', 'src/train.py',
        '-a', cli.arch, '--depth', cli.depth,
        '--max_iter', '10',
        '--epochs', str(cli.epochs), '--annealing', *anneal,
        '--seed', str(cli.seed),
        '--augmentation', cli.method,
        '--aug-params', json.dumps(params),
        '--hyperopt-validation',
        '--metrics-out', str(metrics_path),
        '-l', f'{out_dir.parent.name}_{out_dir.name}',  # separate checkpoint logbooks
        '--download',                    # no-op once CIFAR-10 is on disk
    ]
    if cli.smoke:
        cmd += ['--debug-subset', '256']
    with open(log_path, 'w') as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode

    rows = []
    if metrics_path.exists():
        rows = [json.loads(l) for l in metrics_path.read_text().splitlines() if l.strip()]
    expected = ('Hyperopt validation:' if cli.smoke else
                'Hyperopt validation: 45000 training images, 5000 validation images')
    ok = rc == 0 and len(rows) == cli.epochs and expected in log_path.read_text()
    if not ok:
        consecutive_fails += 1
        print(f'  FAILED (rc={rc}, epochs logged={len(rows)}); see {log_path}', flush=True)
        return {'status': STATUS_FAIL, 'params': params}
    consecutive_fails = 0

    final, best = rows[-1], max(r['pgd'] for r in rows)
    new_file = not csv_path.exists()
    with open(csv_path, 'a', newline='') as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(['trial', 'params', 'final_acc', 'final_pgd', 'best_pgd', 'seed', 'epochs'])
        w.writerow([trial, json.dumps(params), final['acc'], final['pgd'], best, cli.seed, cli.epochs])
    print(f'  final PGD {final["pgd"]:.2f} | best PGD {best:.2f} | final acc {final["acc"]:.2f}', flush=True)
    return {'loss': -final['pgd'], 'status': STATUS_OK, 'params': params,
            'final_acc': final['acc'], 'best_pgd': best}


if pkl_path.exists():
    trials = pickle.loads(pkl_path.read_bytes())
    print(f'Resuming {cli.method}: {len(trials.trials)} trials done', flush=True)
else:
    # Seed the search with the published default as trial 1.
    trials = generate_trials_to_calculate([{k: float(v) for k, v in DEFAULTS[cli.method].items()}])

import hyperopt
_v = tuple(int(x) for x in hyperopt.__version__.split('.')[:3] if x.isdigit())
# hyperopt >= 0.2.7 wants a numpy Generator, older versions a RandomState
rstate = np.random.default_rng(cli.seed) if _v >= (0, 2, 7) else np.random.RandomState(cli.seed)

def n_finished():
    trials.refresh()  # without this the queued default trial is invisible and one extra trial runs
    return len([t for t in trials.trials if t['result'].get('status') in (STATUS_OK, STATUS_FAIL)])


trial_counter = n_finished()  # trial ids are 1-based and continue across resumes
consecutive_fails = 0

tpe_algo = partial(tpe.suggest, n_startup_jobs=cli.n_startup)

def propose_nothing(new_ids, domain, trials, seed):
    return []  # makes fmin evaluate already-queued trials without suggesting new ones

# One eval per fmin call so progress is pickled after every trial.
# fmin runs (max_evals - len(trials)) new suggestions, and len(trials) counts the
# queued default trial, so max_evals = len + 1 is needed to enter its loop at all.
# While the default is still queued, propose_nothing stops fmin after evaluating it.
while n_finished() < cli.max_evals:
    queued = trials.count_by_state_unsynced(JOB_STATE_NEW) > 0
    try:
        fmin(objective, SPACES[cli.method], algo=propose_nothing if queued else tpe_algo,
             max_evals=len(trials.trials) + 1,
             trials=trials, rstate=rstate, show_progressbar=False, return_argmin=False)
    except AllTrialsFailed:
        pass  # hyperopt 0.3 ignores return_argmin here; failures are handled below
    tmp_path = pkl_path.with_suffix('.tmp')
    tmp_path.write_bytes(pickle.dumps(trials))
    tmp_path.replace(pkl_path)
    if consecutive_fails >= 2:
        sys.exit(f'[{cli.method}] 2 trials in a row failed, stopping so a code/env bug '
                 f'does not burn the budget. Fix it, delete {pkl_path}, and re-run.')

good = [t['result'] for t in trials.trials if t['result'].get('status') == STATUS_OK]
if not good:
    sys.exit(f'[{cli.method}] every trial failed; check the logs in {out_dir}')
best = min(good, key=lambda r: r['loss'])
default = next(
    (t['result'] for t in trials.trials
     if t['tid'] == 0 and t['result'].get('status') == STATUS_OK),
    None
)
print(f'\n[{cli.method}] best params: {best["params"]}  final val PGD {-best["loss"]:.2f}')
if default:
    print(f'[{cli.method}] default params: {default["params"]}  final val PGD {-default["loss"]:.2f}')
(out_dir / 'best.json').write_text(json.dumps(best['params'], indent=2))
