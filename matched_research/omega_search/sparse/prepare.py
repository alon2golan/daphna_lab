"""Verify sparse order and gains before running any prospective acquisition."""
import json
from pathlib import Path

import numpy as np
from deep_al.vast_noisy.herding_js_followup20261120 import worker
from selector import Continuation, prepare

PROJECTS = Path('/cs/labs/daphna/tomn/projects')
ORIGINAL = PROJECTS/'cifar100_js_followup_20261120/study'
ROOT = PROJECTS/'cifar100_broadcast_margin_20261129/sparse'


def verify(folder, first, *, uniform=False):
    scene = Continuation(ROOT/'cache')
    with np.load(folder/'query_01.npz') as item:
        np.testing.assert_array_equal(first, item['local_indices'])
    checked = []
    for k in range(2, 21):
        with np.load(folder/f'query_{k:02}.npz') as item:
            weights = np.ones(len(scene.coverage)) if uniform else item['weights']
            query, gains = scene.query(weights)
            np.testing.assert_array_equal(query, item['local_indices'])
            np.testing.assert_allclose(gains/(len(scene.coverage)-(k-1)*100), item['marginal_gains'],
                                       rtol=2e-12, atol=1e-15)
        checked.append([folder.name,k*100])
    print('Verified native acquisition order and gains', folder.name, flush=True)
    return checked


def verify_stronger_weights():
    first = np.load(ROOT/'cache/first.npy')
    plan = worker.reference.checked_plan(ORIGINAL)
    archive = Path(plan['reference_root'])/'trajectories'
    cases = verify(archive/'sym50_js', first) + verify(archive/'sym50_uherding', first)
    (ROOT/'verified_extra.json').write_text(json.dumps(cases, indent=2))


def main():
    plan = worker.reference.checked_plan(ORIGINAL)
    standard = Path(plan['reference_root'])/'trajectories/clean_maxherding'
    matrix = worker.reference.similarity(plan)
    geometry = json.loads((Path(plan['geometry'])/'geometry.json').read_text())
    expected_hash = geometry['files']['rbf']['sha256']
    with np.load(standard/'query_01.npz') as item:
        first = item['local_indices']
    cache = ROOT/'cache'
    if not (cache/'cache.json').is_file():
        prepare(matrix, first, cache, expected_hash)
    meta = json.loads((cache/'cache.json').read_text())
    if meta['rbf_sha256'] != expected_hash:
        raise ValueError('Cached source differs')
    np.testing.assert_array_equal(first, np.load(cache/'first.npy'))
    checked = []
    for folder in (standard, ORIGINAL/'trajectories/clean_broadcast_js',
                   ORIGINAL/'trajectories/sym50_broadcast_js', ORIGINAL/'trajectories/asym50_broadcast_js'):
        checked.extend(verify(folder, first, uniform=folder == standard))
    (ROOT/'verified.json').write_text(json.dumps(dict(cache=meta, matched=checked), indent=2))


if __name__ == '__main__':
    main()
