"""Construct the exact-matching score cache and job manifests before submission."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
BANKS = ['byol', 'simclr', 'imagenet50', 'barlow', 'moco']
CASES = ['clean', 'cifar100n', *[k+str(i) for k in ('sym','asym') for i in (20,30,40,50)]]
PRIMARY = [(b,c) for c in CASES[:2] for b in BANKS[:3] if (b,c) != ('imagenet50','cifar100n')]


def tasks(name, items):
    path = HERE / f'{name}.txt'
    text = ''.join(' '.join(fields)+'\n' for fields in items)
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)


def plan():
    cache = [pd.read_csv(BASE/'graph_variance_weight_20261211/released_controls/accuracy.csv')]
    for b in BANKS:
        frame = pd.read_csv(BASE/f'adaptive_coverage/split_20261208/exports/{b}/accuracy.csv')
        if b=='imagenet50':
            new = pd.read_csv(BASE/'cov085_20261215/accuracy.csv')
            frame = pd.concat([frame[frame.method=='maxherding'],new[new.method=='probcover']])
        cache.append(frame[frame.method.isin(['maxherding','probcover'])].assign(bank=b))
    pd.concat(cache)[['bank','method','condition','budget','seed','annotation_sha256','membership_key',
                      'mlp','one_nn']].to_csv(HERE/'archive_native.csv', index=False)
    tasks('published', [(b,c,'released_uherding','full') for c in CASES for b in BANKS[1:]
                        if (b,c) != ('imagenet50','cifar100n')])
    tasks('discount_mlp', [(b,c,m,'full') for c in CASES
                           for m in ['pc_every_decay','pc_reopen_decay'] for b in BANKS[:3]
                           if (b,c) != ('imagenet50','cifar100n')])
    tasks('reopen_mlp', [(b,c,m,'full') for c in CASES[:6]
                         for m in ['pc_reopen_direct','pc_every_vote'] for b in BANKS[:3]
                         if (b,c) != ('imagenet50','cifar100n')])
    tasks('noise_mlp', [(b,c,m,'full') for c in CASES[2:] + CASES[:2]
                        for m in ['pc_local_gap','pc_votes'] for b in BANKS[:3]
                        if c not in CASES[:2] or (m=='pc_votes' and (b,c) in PRIMARY)])
    tasks('pilot_mlp', [(b,c,m,'full') for m in ['pc_rescue','pc_local_rescue','pc_local_gap','pc_mass']
                        for b,c in PRIMARY])


if __name__ == '__main__':
    plan()
