"""Use the original full-pool sparse Gaussian gains, with the same new votes as ProbCover."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'sparse'))
from selector import Continuation

CACHE = Path('/private/tmp/cov-marginal-20261215')
HASHES = {'byol':'31f8c13336b52bd31cca6c21abf9dc4ecc39d13283243d4dc6581a8206fffb4f',
          'simclr':'aeb9b37305ee7f156c8b873f46237b7830b7fc21d2a99a539915645547692bea',
          'imagenet50':'db88b0df5597073d953f1d72a7375c11a4d3b63aa8bb613854d340f650593516'}


def order(bank, name, x, z, near, g, y, parent, weight):
    cache = CACHE/bank
    assert json.loads((cache/'cache.json').read_text())['rbf_sha256']==HASHES[bank]
    greedy = Continuation(cache)
    selected = np.load(cache/'first.npy')
    np.testing.assert_array_equal(selected, parent[:100])
    current = np.zeros(len(x), dtype=int)
    best = np.full(len(x), -np.inf)
    covered = np.zeros(len(x), dtype=bool)
    for b in range(100,2000,100):
        if name!='mh_unit':
            sim = x @ x[selected[-100:]].T
            k = sim.argmax(1)
            v = sim[np.arange(len(x)), k]
            current = np.where(v>best,k+b-100,current)
            best = np.maximum(v,best)
            covered[g[selected[-100:]].indices] = True
        if name == 'mh_unit':
            omega = np.ones(len(x))
        else:
            omega = weight(name.replace("mh_", "pc_"), z, near, g, covered, current, selected, y[selected])
        if not omega[~greedy.acquired].any():
            omega = np.ones(len(x))
        batch, _ = greedy.query(omega)
        if name=='mh_unit':
            np.testing.assert_array_equal(batch,parent[b:b+100])
        selected = np.r_[selected,batch]
    assert len(selected)==len(np.unique(selected))==2000
    return selected
