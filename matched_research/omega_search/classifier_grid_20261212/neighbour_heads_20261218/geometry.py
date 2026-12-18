"""Compute the four fixed representations once per training pool, using the A–D code."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from common import OLD, arr, checked, BANKS
from study import unit, transform, geometry, neighbors

HERE = Path(__file__).resolve().parent
SPECS = {13: (.75, 1.25), 50: (.5, .75), 75: (.75, 1.25), 0: (0, .4)}


@torch.inference_mode()
def prepare(bank):
    torch.set_num_threads(4)
    m, el = checked(bank)
    val = np.load(Path(m['source'])/'inputs'/('validation.npy' if bank=='imagenet50'
                                              else 'partitions/validation_indices.npy'))
    x = arr(m['train'], m['raw_hash'])
    np.testing.assert_array_equal(np.sort(np.r_[el, val]), np.arange(len(x)))
    z = unit(torch.from_numpy(x[el]).float())
    del x
    ref = arr(OLD/(bank+'.npz'), m['input_hash'])['near']
    assert hashlib.sha256(ref.tobytes()).hexdigest() == m['neighbor_hash']
    assert ref.shape == (len(z),13) and not (ref == np.arange(len(el))[:,None]).any()
    test = arr(Path(m['view'])/'test_features.npy', m['test_features_sha256'])
    q = unit(torch.from_numpy(test).float())
    assert len(q) == m['test_count']
    centered = torch.cat((z,q)) - z.double().mean(0).float()
    folder = HERE/'cache'/bank
    folder.mkdir(exist_ok=True, parents=True)
    print(bank,z.shape,q.shape,'computing training neighbours')
    close = neighbors(z)
    assert not (close == torch.arange(len(z))[:,None]).any()
    for k, (lam, alpha) in SPECS.items():
        idx = None if not k else (torch.from_numpy(ref).long() if k==13 else close[:,:k].contiguous())
        matrix = transform(centered, geometry(z,idx), lam, alpha).numpy()
        assert np.isfinite(matrix).all()
        tmp = folder/f'{k}.tmp.npy'
        np.save(tmp, matrix)
        tmp.replace(folder/f'{k}.npy')
        print('Ready',bank,k,matrix.shape)


if __name__ == '__main__':
    prepare(BANKS[int(sys.argv[1])])
