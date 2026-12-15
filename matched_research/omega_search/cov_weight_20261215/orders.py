"""Archive only selected indices, without annotations, features, or model checkpoints."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent


def main():
    groups={}
    for f in ROOT.glob('*/orders/*/*.npz'):
        key='/'.join(f.relative_to(ROOT).with_suffix('').parts)
        with np.load(f) as h:
            groups[key]=h['local'].astype('<i4')
    for group in ('repeats','discount_repeats','unseen','closer_repeats','locked','majority','switch_repeats','owner_repeats','reach_repeats','reach_five','region_fallback_retest','two_retest','two_half_retest'):
        for f in (ROOT/group).glob('*/*.npz'):
            with np.load(f) as h:
                for m in h.files:
                    key='/'.join([*f.relative_to(ROOT).with_suffix('').parts,m])
                    groups[key]=h[m].astype('<i4')
    assert all(len(set(rows))==len(rows) and len(rows) in (1400,2000) for rows in groups.values())
    receipt=[]
    for key,values in sorted(groups.items()):
        receipt.append(dict(order=key,length=len(values),sha256=hashlib.sha256(values.tobytes()).hexdigest()))
    pd.DataFrame(receipt).to_csv(ROOT/'order_keys.csv',index=False)
    np.savez_compressed(ROOT/'selected_indices.npz',**dict(sorted(groups.items())))
    with np.load(ROOT/'selected_indices.npz') as h:
        for key,values in groups.items():
            np.testing.assert_array_equal(h[key],values)
    print('Verified',len(groups),'training-pool index arrays')


if __name__=='__main__':
    main()
