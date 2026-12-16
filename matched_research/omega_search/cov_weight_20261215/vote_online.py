"""Match the immediate graph discount and change only the overlap function."""
import sys
import hashlib

import numpy as np
import pandas as pd

from evidence import HERE, BANKS, inputs, make_kernel, pilot, sha, centered
from immediate import immediate
from class_report import stats
from noise_report import KEY
from evidence_score import paired, SETS


def generate(b):
    x, _, _, _, y, frozen, _, near, z, _ = inputs(b)
    assert b == 'imagenet50' or 'cifar100n' in y
    k = make_kernel(b, x, frozen, near, z)
    a = immediate(k, z, features=centered(x))
    ref = np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
    assert a[0] == ref[0] and len(np.unique(a)) == len(a) == 2000
    print(b, len(np.setdiff1d(a[:100],ref[:100])), len(np.setdiff1d(a[:1400],ref[:1400])))
    np.savez_compressed(HERE/f'vote_online_{b}.npz', ids=a)


def lock(banks=BANKS, stem="vote_online"):
    pins = pd.DataFrame([dict(bank=b, method='instantf', seed=0,
        order_digest=sha(np.load(HERE/f'vote_online_{b}.npz')['ids'])) for b in banks])
    path = HERE/f'{stem}_lock.csv'
    text = pins.to_csv(index=False).encode()
    if path.exists():
        assert path.read_bytes() == text
    else:
        path.write_bytes(text)
    print(hashlib.sha256(text).hexdigest(), flush=True)


def report(banks=BANKS, stem="vote_online"):
    pins = pd.read_csv(HERE/f'{stem}_lock.csv').set_index('bank')
    rows = []
    for b in banks:
        x, test, truth, eligible, y, _, _, _, _, ann = inputs(b)
        assert b == 'imagenet50' or 'cifar100n' in y
        a = np.load(HERE/f'vote_online_{b}.npz')['ids']
        ref = np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
        assert pins.loc[b].order_digest == sha(a) and a[0] == ref[0]
        sim = test @ x[a].T
        for n in range(100,2001,100):
            idx = a[:n]
            owner = idx[sim[:,:n].argmax(1)]
            for c, labels in y.items():
                rows.append(dict(bank=b, method='instantf', condition=c, budget=n, seed=0,
                          annotation_sha256=ann[c][1], membership_key=pilot.membership(eligible[idx],labels[idx]),
                          one_nn=100*np.mean(labels[owner]==truth), vs_parent=len(np.setdiff1d(idx,ref[:n]))))
    df = pd.DataFrame(rows)
    assert len(df) == sum(180 if b=='imagenet50' else 200 for b in banks) and not df.duplicated(KEY).any()
    df.to_csv(HERE/f'{stem}.csv', index=False, float_format='%.7f')
    q = paired(list(SETS)).merge(df[KEY+['one_nn']].rename(columns={'one_nn':'instantf'}),on=KEY,validate='one_to_one')
    if stem == 'vote_online':
        batch = pd.read_csv(HERE/'vote_trials.csv').query('method=="meanf"')
        q = q.merge(batch[KEY+['one_nn']].rename(columns={'one_nn':'meanf'}), on=KEY, validate='one_to_one')
    assert len(q) == len(df)
    refs = ['now3','scalar','originals','extended','with_npc','maxherding','uherding','fine_pc','budget_oracle']
    if 'meanf' in q:
        refs.append('meanf')
    out = pd.DataFrame(stats(q,'1NN',['instantf'],refs,[1400,2000]))
    out.to_csv(HERE/f'{stem}_summary.csv',index=False,float_format='%.7f')
    print(out.query("condition=='clean' and limit==1400 and reference in ['now3','meanf','originals','extended']")[['bank','reference','wins','mean_pp']].round(3))


if __name__ == '__main__':
    others = ['barlow','moco']
    for key in sys.argv[1:]:
        if key == 'lock_extra':
            lock(others, 'vote_other')
        elif key == 'report_extra':
            report(others, 'vote_other')
        elif key == 'lock':
            lock()
        elif key == 'report':
            report()
        else:
            assert key in BANKS+others
            generate(key)
