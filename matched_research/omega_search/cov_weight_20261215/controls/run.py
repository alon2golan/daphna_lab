"""Use both pinned U-Herding implementations on the locked annotation vectors."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
CONTROL = BASE.parent / "prototype_paper_controls_20261211"
PINS = {
    CONTROL / "controls.py": "7b2b33b2c57361d8e997905e35cf7e47acfe8e095e86dfa31a16abf94744ebd3",
    CONTROL / "fresh_full.py": "d69bc66a21d2e7c25e7ed1bc42182b04e8d99561d545458d1c5da3a268117b5e",
    BASE.parent / "prototype_transfer_20261211/transfer.py": "92ee881a1aa1f05554a4666ca63fcf0e63b681bb392d6c1a38837b6adbd5dde7",
}
for path, expected in PINS.items():
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
sys.path.insert(0, str(CONTROL))
import controls as core
import fresh_full


def membership(rows, labels):
    h = hashlib.sha256()
    for x in rows, labels:
        a = np.ascontiguousarray(x, dtype=np.int64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def annotation(task):
    bank, draw, c = (task[k] for k in ('bank','draw','condition'))
    assert (CONTROL / 'full_replay' / bank / 'verified.sha256').is_file()
    if draw == 'fixed':
        assert c == 'cifar100n' and bank != 'imagenet50'
        return None
    assert 2026121511 <= int(draw) <= 2026121515 and c in ('sym20','sym30','sym40','sym50')
    dataset = 'image' if bank == 'imagenet50' else 'cifar'
    full = BASE / 'inputs' / f'{dataset}_{draw}_{c}.npy'
    assert core.transfer.sha(full) == task['annotation_sha256']
    return full


def run(index, task, method):
    assert method in ('released_uherding', 'uherding')
    bank, draw, c, sha = (task[k] for k in ('bank','draw','condition','annotation_sha256'))
    full = annotation(task)
    src, view, eligible, ann, obs, truth = core.archive(bank)
    if full is None:
        assert ann[c][1] == sha
    else:
        y = np.load(full)
        assert sha != ann[c][1] and y.shape == np.load(ann['clean'][0]).shape
        ann = {**ann, c: (full, sha)}
        obs = {**obs, c: y[eligible]}
    context = src, view, eligible, ann, obs, truth
    core.ROOT = BASE / 'trajectories' / draw
    core.archive = lambda name: context
    if method == 'released_uherding':
        core.released(bank, c)
    else:
        fresh_full.acquire(bank, c, context)
    with np.load(core.path(bank, c, method)) as data:
        ids, rows, labels = (data[k] for k in ('local','rows','known'))
    assert len(ids) == len(np.unique(ids)) == 1400 and ids.min() >= 0
    np.testing.assert_array_equal(eligible[ids], rows)
    np.testing.assert_array_equal(obs[c][ids], labels)
    unit = core.worker.a.unit_features
    sim = unit(np.load(view/'test_features.npy')) @ unit(np.load(view/'train_features.npy', mmap_mode='r')[ids]).T
    output = []
    for b in range(100, 1401, 100):
        prediction = labels[sim[:, :b].argmax(1)]
        assert prediction.shape == truth.shape
        output.append(dict(bank=bank, draw=draw, condition=c, budget=b, method=method, seed=0,
            annotation_sha256=sha, membership_key=membership(rows[:b], labels[:b]),
            one_nn=float(100*np.mean(prediction == truth))))
    score = BASE / 'scores' / f'{index:02d}_{method}.csv'
    tmp = score.with_suffix('.pending')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(output)
    tmp.replace(score)
    print('Verified', bank, draw, c, method, len(output), flush=True)


if __name__ == '__main__':
    tasks = json.loads((BASE/'tasks.json').read_text())
    assert len(tasks) == len({(t['bank'],t['draw'],t['condition']) for t in tasks}) == 62
    if sys.argv[1] == 'verify':
        for task in tasks:
            annotation(task)
        print('Source pins and 62 control inputs verified')
    else:
        i = int(sys.argv[1])
        run(i, tasks[i], sys.argv[2])
