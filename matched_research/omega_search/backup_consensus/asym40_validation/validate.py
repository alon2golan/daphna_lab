"""Full-pool native confirmation on two previously unused asymmetric-40 annotation draws."""
import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import native
from native import worker
from original_bootstrap import target_weights
from snapshot_io import use_copied_inputs
from deep_al.vast_noisy.noise import generate_noise

STUDY = native.PROJECTS / 'cifar100_asym40_confirmation_20261202'
SEEDS = (20261231, 20270101)
METHODS = ('uherding', 'margin_bootstrap', 'bootstrap', 'maxherding', 'js')
BUDGETS = list(range(100, 2001, 100))
digest = worker.a.manifests.file_hash


def prepare():
    plan = worker.checked_plan(native.GRID)
    archive = plan['noises']['asym40']
    provenance = worker.source.read(native.GRID / 'inputs/provenance.json')
    clean = Path(provenance['files']['train.labels'])
    if (digest(clean) != provenance['sha256']['train.labels'] or digest(native.HUMAN/'human.npy') != native.HUMAN_HASH
            or plan['noises']['cifar100n']['observed_sha256'] != native.HUMAN_HASH):
        raise ValueError('Changed clean or human annotations')
    clean = np.load(clean)
    np.testing.assert_array_equal(clean, np.load(native.HUMAN/'clean.npy'))
    if (plan['eligible_count'], plan['test_count'], plan['validation_count'], plan['epochs'], plan['seed']) != (45000,10000,5000,300,0) or plan['budgets'] != BUDGETS:
        raise ValueError('Different native training plan')
    cfg = SimpleNamespace(train_labels=clean, classes=100, dataset='cifar100')
    groups = native.PROJECTS/'cifar100_published_controls_45k_20261129/inputs/superclasses.json'
    if digest(groups) != 'cd0b84973042743f1719cccfb94939d784659737e2aa74f46e86e8bcf25886ce':
        raise ValueError('Different noise superclass map')
    original, transition, _, _ = generate_noise(cfg, 'asym', .4, 0, str(groups))
    np.testing.assert_array_equal(original, np.load(archive['observed_path']))
    with np.load(archive['path']) as bundle:
        np.testing.assert_array_equal(transition, bundle['transition'])
    hashes = {archive['observed_sha256']}
    first = np.load(native.STOCK/'uniform/after_0000.npz')['local_indices']
    eligible = np.load(native.STOCK/'inputs/eligible.npy')
    initial = {}
    for seed in SEEDS:
        root = STUDY/str(seed)
        root.mkdir(exist_ok=True)
        expected, t, info, _ = generate_noise(cfg, 'asym', .4, seed, str(groups))
        np.testing.assert_array_equal(t, transition)
        observed = root/'observed.npy'
        if observed.exists():
            np.testing.assert_array_equal(expected, np.load(observed))
        else:
            np.save(observed, expected)
        checksum = digest(observed)
        if checksum in hashes:
            raise ValueError('Repeated annotation vector')
        hashes.add(checksum)
        initial[seed] = worker.study.membership_key(eligible[first], expected[eligible[first]])
        if len(set(initial.values())) != len(initial):
            raise ValueError('Different draws gave the same first observed labels')
        tasks = [dict(id='asym40_'+m, method=m, condition='asym40', noise_type='asym', noise_rate=.4) for m in METHODS]
        info.update(path=str(archive['path']), observed_path=str(observed), observed_sha256=checksum,
                    transition_source_sha256=archive['sha256'], noise_draw=seed)
        # Only the original transition is reused; the observation bundle belongs to this draw.
        path = root/'noise.npz'
        if not path.exists():
            np.savez(path, observed=expected, transition=t)
        with np.load(path) as bundle:
            np.testing.assert_array_equal(expected, bundle['observed'])
            np.testing.assert_array_equal(t, bundle['transition'])
        info.update(path=str(path), sha256=digest(path))
        current = dict(plan, methods=list(METHODS), tasks=tasks, noises={'asym40':info}, requested_evaluations=len(tasks)*len(BUDGETS))
        if not (root/'inputs').exists():
            (root/'inputs').symlink_to(native.GRID/'inputs', target_is_directory=True)
        (root/'uniform').mkdir(exist_ok=True)
        for file in (native.STOCK/'uniform').glob('after_*.npz'):
            copy = root/'uniform'/file.name
            if not copy.exists():
                copy.symlink_to(file)
        worker.write(root/'plan.json', current)
        print(seed, checksum, info['realized_rate'], flush=True)


def run(index):
    draw = SEEDS[index // len(METHODS)]
    root = STUDY/str(draw)
    plan = worker.checked_plan(root)
    task = plan['tasks'][index % len(METHODS)]
    use_copied_inputs(worker.evaluate.inputs)
    if task['method'] in ('maxherding','js','uherding'):
        worker.run(root, plan, task)
        return
    matrix = worker.similarity(plan)
    original = worker.study.acquisition_weights
    if task['method'] == 'margin_bootstrap':
        first_margin = root/'trajectories/asym40_uherding/query_02.npz'
        deadline = time.monotonic() + 1200
        while not first_margin.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Same-draw U-Herding calibration unavailable: {first_margin}')
            time.sleep(5)
        arrays, eligible, cfg = worker.load_data(root, plan)
        features = np.asarray(arrays['train.features'][eligible])
        normalized = worker.a.unit_features(features)

    def scores(graph, labeled, observed, classes):
        additive = target_weights(matrix, labeled, observed, 'bootstrap')
        if task['method'] == 'bootstrap':
            return additive, {}
        if len(labeled) == 100:
            # This draw's U-Herding arm made the same 100 purchases and supplies the common margin.
            u = root/'trajectories/asym40_uherding'
            with np.load(u/'query_01.npz') as q:
                np.testing.assert_array_equal(labeled, q['local_indices'])
                np.testing.assert_array_equal(observed, q['observed_annotations'])
            with np.load(u/'query_02.npz') as q:
                np.testing.assert_array_equal(labeled, q['previous_local_rows'])
                v = q['weights']
        else:
            folder = root/'trajectories'/task['id']/f'calibration_{len(labeled):04d}'
            v,_ = worker.evaluate.calibrated_margin(features, normalized, labeled, observed, cfg, folder)
        return v*additive, dict(margin=v, additive=additive)

    worker.js_replay = scores
    worker.study.acquisition_weights = lambda method, size, labeled, js=None, margin=None: original('js', size, labeled, js=js)
    worker.run(root, plan, task)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare','collect',*map(str, range(10))])
    action = p.parse_args().action
    if action == 'prepare':
        prepare()
    elif action == 'collect':
        for seed in SEEDS:
            native.ROOT = STUDY/str(seed)
            native.collect()
            trajectory = native.ROOT/'trajectories'
            names = ('uherding','bootstrap','margin_bootstrap')
            first = [trajectory/f'asym40_{arm}'/'query_02.npz' for arm in names]
            if all(file.is_file() for file in first):
                with np.load(first[0]) as u, np.load(first[1]) as b, np.load(first[2]) as product:
                    np.testing.assert_array_equal(u['previous_local_rows'], product['previous_local_rows'])
                    np.testing.assert_array_equal(b['previous_local_rows'], product['previous_local_rows'])
                    np.testing.assert_array_equal(u['weights'], product['margin'])
                    np.testing.assert_array_equal(b['weights'], product['additive'])
                    np.testing.assert_array_equal(u['weights'] * b['weights'], product['weights'])
    else:
        run(int(action))
