"""Independent NumPy checks of saved final scientific artifacts."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def features(theta, x):
    h = x.copy()
    for k in (0, 40):
        a = theta[k:k+16].reshape(8, 2)
        b = theta[k+16:k+32].reshape(2, 8)
        h = h + np.tanh(h @ a.T + theta[k+32:k+40]) @ b.T
    return h


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    config = json.loads((output / 'config.json').read_text())
    methods = ('gd', 'rpb', 'opb')
    checks = []
    def require(condition, name):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    trials = json.loads((output / 'tuning_trials.json').read_text())
    require(len(trials) == len(config['candidates']) * len(config['development_seeds']), 'All scheduled tuning trials retained')
    selections = json.loads((output / 'selections.json').read_text())
    candidates = json.loads((output / 'tuning_candidates.json').read_text())
    require(selections['test_data_used'] is False, 'Selection records no test access')
    for method in methods:
        eligible = [r for r in candidates if r['method'] == method and r['eligible']]
        best = min(eligible, key=lambda r: (r['mean_validation_loss'], -r['mean_validation_accuracy'], r['candidate_id']))
        require(best['candidate_id'] == selections['methods'][method]['candidate_id'], f'{method}: selected validation optimum')
    endpoints = read_csv(output / 'endpoints.csv')
    require(len(endpoints) == len(config['formal_seeds']) * 3 * 2, 'All formal endpoints present')
    maximum_metric_error = 0.0
    maximum_movement_error = 0.0
    for seed in config['formal_seeds']:
        sid = seed['id']
        with np.load(output / 'data' / f'{sid}.npz', allow_pickle=False) as archive:
            data = dict(archive)
        for split, n in (('train', 256), ('validation', 256), ('test', 2000)):
            require(data['x_'+split].shape == (n, 2) and data['y_'+split].shape == (n,), f'{sid}: complete {split} split')
        for method in methods:
            stem = f'{sid}_{method}'
            with np.load(output / 'trajectories' / f'{stem}.npz', allow_pickle=False) as archive:
                trajectory = dict(archive)
            metadata = json.loads((output / 'trajectories' / f'{stem}.json').read_text())
            weights, times, movement = trajectory['thetas'], trajectory['core_seconds'], trajectory['cumulative_movement']
            require(weights.shape == (len(times), 80) and np.isfinite(weights).all(), f'{stem}: finite complete parameter snapshots')
            require(np.array_equal(weights[0], data['initial_theta']), f'{stem}: paired initial parameters')
            require(np.all(np.diff(times) > 0) and np.all(np.diff(movement) >= 0), f'{stem}: increasing time and cumulative movement')
            require(np.array_equal(trajectory['steps'], np.arange(len(times))), f'{stem}: consecutive updates retained')
            index = metadata['time_index']
            require(times[index] <= config['time_budget_seconds'] < times[index+1], f'{stem}: correct last-completed time endpoint')
            for row in [r for r in endpoints if r['seed_id'] == sid and r['method'] == method]:
                step = int(row['step'])
                for split in ('train', 'validation', 'test'):
                    score = features(weights[step], data['x_'+split]).sum(axis=1) / np.sqrt(2)
                    labels = data['y_'+split]
                    loss = np.logaddexp(0, -labels * score).mean()
                    accuracy = np.mean(np.where(score >= 0, 1, -1) == labels)
                    error = max(abs(loss-float(row[split+'_loss'])), abs(accuracy-float(row[split+'_accuracy'])))
                    maximum_metric_error = max(maximum_metric_error, error)
                    require(error < 1e-10, f'{stem}/{row["endpoint"]}/{split}: independently reproduced metrics')
            for step in (1, 100, config['steps']):
                increment = np.linalg.norm(features(weights[step], data['x_train']) - features(weights[step-1], data['x_train'])) / np.sqrt(len(data['x_train']))
                error = abs(increment - (movement[step] - movement[step-1]))
                maximum_movement_error = max(maximum_movement_error, error)
                require(error < 1e-10, f'{stem}/{step}: independent RMS displacement')
    probes = read_csv(output / 'probes.csv')
    probe_candidates = json.loads((output / 'probe_candidates.json').read_text())
    require(len(probes) == 5*3*6, 'All 90 predeclared checkpoint probes present')
    require(len(probe_candidates) == (90+60)*8, 'All 1200 probe candidates retained')
    require(all(c['model']['status'] == 'completed' for c in probe_candidates), 'All probe candidates converged')
    models = json.loads((output / 'probe_models.json').read_text())
    require(len(models) == 150, 'All selected probe models retained')
    for selected in models:
        cs = [c for c in probe_candidates if c['state_id'] == selected['state_id']]
        best = min(cs, key=lambda c: (c['validation_loss'], -c['model']['alpha']))
        require(best['model']['alpha'] == selected['selected_alpha'], selected['state_id']+': validation-selected probe')
    summary = json.loads((output / 'summary.json').read_text())
    for aggregate in summary['endpoints']:
        rows = [r for r in endpoints if r['method'] == aggregate['method'] and r['endpoint'] == aggregate['endpoint']]
        values = np.array([float(r['test_accuracy']) for r in rows])
        require(abs(values.mean()-aggregate['test_accuracy_mean']) < 1e-14 and abs(values.std(ddof=1)-aggregate['test_accuracy_std']) < 1e-14, f'{aggregate["method"]}/{aggregate["endpoint"]}: mean and sample SD')
    figure_paths = [output/'figures'/f'{n:02d}_{name}.{ext}' for n, name in enumerate(('iterations','core_time','linear_probes','feature_clouds','jacobian_spectra','local_diagnostics','matched_movement'), 1) for ext in ('pdf','svg','png')]
    require(all(path.exists() and path.stat().st_size > 1000 for path in figure_paths), 'All seven figures exported in all three formats')
    result = {'passed': True, 'checks_passed': len(checks), 'maximum_independent_metric_error': maximum_metric_error, 'maximum_independent_movement_error': maximum_movement_error, 'checks': checks}
    (output/'audit.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k != 'checks'}))


if __name__ == '__main__':
    main()
