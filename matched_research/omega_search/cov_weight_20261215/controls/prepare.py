"""Build fresh annotation inputs separately. Keep all label arrays outside the repository."""
import hashlib
from pathlib import Path
import sys
import numpy as np
import json
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
from unseen import annotated
from pilot import validated, metadata, digest, local

STAGE=Path('/private/tmp/cov-u-inputs-20261215')
SEEDS=tuple(range(2026121511,2026121516))


def write():
    STAGE.mkdir(exist_ok=True)
    cases=('sym20','sym30','sym40','sym50')
    jobs=[]
    for bank in ('byol','simclr','imagenet50'):
        _,_,_,eligible,obs,_,_=validated(bank)
        info=metadata(bank)
        clean=np.load(local(info['annotations']['clean'][0]))
        for c in cases:
            np.testing.assert_array_equal(annotated(bank,clean,c,0)[eligible],obs[c])
        if bank!='imagenet50':
            jobs.append(dict(bank=bank,draw='fixed',condition='cifar100n',annotation_sha256=info['annotations']['cifar100n'][1]))
        for draw in SEEDS:
            for c in cases:
                y=annotated(bank,clean,c,draw)
                dataset='image' if bank=='imagenet50' else 'cifar'
                path=STAGE/f'{dataset}_{draw}_{c}.npy'
                if path.exists():np.testing.assert_array_equal(np.load(path),y)
                else:np.save(path,y)
                assert digest(path)!=info['annotations'][c][1]
                jobs.append(dict(bank=bank,draw=str(draw),condition=c,annotation_sha256=digest(path)))
    assert len(jobs)==62
    jobs.sort(key=lambda j:(j['draw']!='fixed',j['draw'],j['condition'],j['bank']))
    (BASE/'tasks.json').write_text(json.dumps(jobs,indent=2)+'\n')
    print('Verified',len(jobs),'inputs for U-Herding refresh')


if __name__=='__main__':write()
