"""Reuse the original ImageNet50 selector and evaluator on the audited 0.85 graph."""
from pathlib import Path
import sys
import numpy as np
import grid

HERE = Path(__file__).resolve().parent
grid.ROOT = HERE
grid.GEOM = HERE / "geometry"
grid.ARMS = (
    "maxherding", "outer_bootstrap_support", "probcover", "radius_outer_bootstrap",
    "uncovered_support", "radius_count", "inner_bootstrap_support", "radius_inner_bootstrap",
    "hybrid_inner_lc5", "radius_inner_lc5", "hybrid_outer_lc5", "radius_outer_lc5",
)


def select(i):
    c, m = grid.task(i)
    eligible = np.load(grid.INPUT / 'eligible.npy')
    with np.load(HERE / 'pc_r085.npz') as prior:
        ids = prior['local']
        np.testing.assert_array_equal(eligible[ids], prior['rows'])
    if m == 'probcover':
        # The first batch is also verified by the published selector in split_rules.
        order = grid.base.released_probcover(grid.load_npz(grid.GEOM / 'radius.npz'))
        np.testing.assert_array_equal(order[:1400], ids)
        # Each plain task works in its own geometry folder. Never overwrite the shared input.
        grid.GEOM = HERE / ('plain_' + c)
        grid.GEOM.mkdir(exist_ok=True)
        for key in ('cache','radius.npz','rbf.npy'):
            dest = grid.GEOM / key
            if not dest.exists():
                dest.symlink_to(HERE / 'geometry' / key)
        np.save(grid.GEOM / 'probcover_order.npy', order)
        grid.select(i)
    else:
        grid.select(i)
    with np.load(HERE / 'orders' / c / (m + '.npz')) as h:
        rows, y = h['rows'], h['known']
        start = ids if m == 'probcover' or m.startswith('radius_') else np.load(grid.GEOM / 'cache/first.npy')
        np.testing.assert_array_equal(h['local'][:100], start[:100])
    # Report 1NN immediately, independently of the GPU queue.
    test = grid.worker.a.unit_features(grid.features('test'))
    truth = np.load(grid.BANK / 'test_targets.npy')
    raw = grid.features('train')[rows]
    scores = []
    sim = test @ grid.worker.a.unit_features(raw).T
    for b in grid.BUDGETS:
        nn = y[sim[:, :b].argmax(axis=1)]
        scores.append(dict(condition=c, method=m, budget=b, one_nn=100*np.mean(nn == truth),
                           membership_key=grid.worker.study.membership_key(rows[:b], y[:b])))
    grid.base.write(HERE / 'early' / f'{c}_{m}.csv', scores)


if __name__ == '__main__':
    mode, n = sys.argv[1], int(sys.argv[2])
    print(mode, n, grid.task(n), flush=True)
    {'select':select, 'fit':grid.fit}[mode](n)
