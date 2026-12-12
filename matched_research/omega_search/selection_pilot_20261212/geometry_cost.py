"""Wall time of one bank's train-only geometry, separate from any classifier or scoring."""
import hashlib
import json
from time import perf_counter
import sys

import numpy as np
import pandas as pd

from bank import HERE, CACHE, validated

sys.path.insert(0, str(HERE.parent/'prototype_transfer_20261211'))
import transfer
sys.path.insert(0, str(HERE.parents[1]/'local_evidence'))
import geometry


def benchmark(bank):
    assert transfer.sha(HERE.parents[1]/'local_evidence/geometry.py') == transfer.PINS['geometry.py']
    train = validated(bank)[0]
    n, d = train.shape
    start = perf_counter()
    neighbors = transfer.neighbors(train)
    seconds = perf_counter()-start
    pin = json.loads((HERE.parent/'prototype_maxherding_20261211'/bank/'audit.json').read_text())['neighbor_hash']
    h = hashlib.sha256(neighbors.astype('<i4').tobytes()).hexdigest()
    assert h == pin, '13-neighbor order differs from the original run'
    print(bank, '13-neighbor search seconds', round(seconds,3), 'same hash', h == pin, flush=True)
    np.save(CACHE/f'{bank}_exact13.npy',neighbors)
    train = train/np.linalg.norm(train, axis=1, keepdims=True)
    rows=[]
    for mode in ('global','local'):
        t=perf_counter()
        z = train if mode=='global' else geometry.local_residuals(train, neighbors)
        made=perf_counter()
        r = z.astype(np.float64)
        r -= r.mean(axis=0)
        cov = r.T @ r / n
        done = perf_counter()
        eig, vec = np.linalg.eigh(cov)
        floor = eig.mean() * 1e-6
        transform = (vec*np.maximum(eig, floor)**-.25) @ vec.T
        ready = perf_counter()
        assert floor>0 and np.isfinite(transform).all()
        rows.append(dict(bank=bank,mode=mode,n=n,d=d,precision='float64',cov_mib=cov.nbytes/2**20,
            search_s=seconds if mode=='local' else 0, residuals_s=made-t, covariance_s=done-made,
            eig_and_map_s=ready-done, train_geometry_s=ready-t+(seconds if mode=='local' else 0),
            cached_neighbors_s=ready-t, raw13_hash=h, identical_to_archive=h==pin))
        del r, z, transform, cov, eig, vec
    frame=pd.DataFrame(rows)
    print(frame.drop(columns='raw13_hash').round(3).to_string(index=False),flush=True)
    frame.to_csv(HERE/(bank+'_geometry_time.csv'),index=False,float_format='%.6f')


if __name__=='__main__':
    for bank in sys.argv[1:]:
        benchmark(bank)
