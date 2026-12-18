"""Pack the three test draws for Streamlit after independently verifying the validation lock."""
import csv
import json
import numpy as np
from design import HOME, BANKS, BUDGETS, CASES, PIN, ALL, ARCHIVE, ORIGINAL, LOCALS
from lock import choose, read_scores

APP = HOME.parents[4] / 'vast_herding_dashboard_20261120'
KEYS = [*ALL, *ORIGINAL, 'blend13_g0.4_b15']


def build():
    lock = json.loads((HOME / 'locked.json').read_text())
    if lock != choose() or lock['pin'] != PIN:
        raise ValueError('Validation choices differ from the pre-test lock')
    with (HOME / 'order_pins.csv').open() as f:
        orders = {(row['bank'], int(row['draw'])): row['order_sha256'] for row in csv.DictReader(f)}
    # Draw, method, feature bank, selector, condition, budget.
    scores = np.full((3, len(KEYS), len(BANKS), 3, len(CASES), len(BUDGETS)), np.nan)
    with np.load(APP / 'neighbour_extended.npz', allow_pickle=False) as archive:
        for b, bank in enumerate(BANKS):
            for folder in ('validation', 'test0', 'test1', 'test2'):
                validation = folder == 'validation'
                draw = 0 if validation else int(folder[-1])
                with np.load(HOME / 'counts' / folder / (bank + '.npz'), allow_pickle=False) as raw, \
                     np.load(HOME / 'prior' / folder / (bank + '.npz'), allow_pickle=False) as prior:
                    if str(raw['order_sha']) != orders[bank, draw] or str(prior['pin']) != PIN:
                        raise ValueError('Label history or protocol changed')
                    for k in prior.files:
                        if k != 'pin':
                            limit = 0 if k in ARCHIVE else 2
                            np.testing.assert_allclose(raw[k], prior[k], atol=limit, rtol=0)
                if validation:
                    continue
                data = read_scores(folder, bank)
                names = archive['repeats' if draw else 'keys'].tolist()
                legacy = archive[bank + str(draw)]
                for key, old in [('blend13_g0.4_b15','fusion0.4_b15'),
                                 ('blend13_g0.4_b30','fusion0.4_b30'),
                                 ('reg100','joint100_l0.5_a0.75')]:
                    curve = legacy[names.index(old), :, :, :20, 1].astype(float)
                    collapsed = np.stack([curve[:10].mean(0), curve[10], curve[11]])
                    measured = 100 * collapsed / archive[bank + '_den'][1]
                    if key in data:
                        np.testing.assert_allclose(measured, data[key], atol=0.081, rtol=0)
                    else:
                        data[key] = measured
                for i, key in enumerate(KEYS):
                    arr = data[key]
                    block = scores[draw, i, b]
                    if ALL.get(key, {}).get('family') == 'D':
                        block[:, 0] = arr[:, 0]
                        if bank != 'imagenet50':
                            block[:, 5] = arr[:, 1]
                    else:
                        block[:, :arr.shape[1]] = arr
    config = dict(choices=lock['choices'], settings=ALL, triples=LOCALS, validation=lock['validation'],
                  banks=BANKS, cases=CASES, budgets=BUDGETS, keys=KEYS, pin=PIN)
    np.savez_compressed(APP / 'neighbour_interpolation.npz', scores=scores, config=json.dumps(config))
    print('Verified all 12 inputs and packed', scores.shape, 'with', np.isfinite(scores).sum(), 'scores')


if __name__ == '__main__':
    build()
