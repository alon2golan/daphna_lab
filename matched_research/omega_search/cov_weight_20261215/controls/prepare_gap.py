"""Prepare the three-draw U-Herding controls, reusing the two existing human jobs."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import prepare

HERE=Path(__file__).resolve().parent
STAGE=Path('/private/tmp/cov_gap_u_20261216')
SEEDS=tuple(range(2026121601,2026121604))

def build():
    from pilot import validated,metadata,local,digest
    from unseen import annotated
    inputs=STAGE/'inputs'
    inputs.mkdir(parents=True,exist_ok=True)
    jobs=json.loads((HERE/'tasks.json').read_text())[:2]
    assert [t['bank'] for t in jobs]==['byol','simclr']
    assert all(t['draw']=='fixed' and t['condition']=='cifar100n' for t in jobs)
    for bank in ['byol','simclr','imagenet50']:
        _,_,_,eligible,obs,_,_=validated(bank)
        info=metadata(bank)
        clean=np.load(local(info['annotations']['clean'][0]))
        rows=pd.read_csv(HERE.parent/f'gap_draws_{bank}.csv')
        if bank!='imagenet50':
            human=next(t for t in jobs if t['bank']==bank and t['draw']=='fixed')
            assert info['annotations']['cifar100n'][1]==human['annotation_sha256']
            assert rows[rows.draw.eq(0)].annotation_sha256.eq(human['annotation_sha256']).all()
        for c in ['sym20','sym30','sym40','sym50']:
            np.testing.assert_array_equal(annotated(bank,clean,c,0)[eligible],obs[c])
            for draw in SEEDS:
                y=annotated(bank,clean,c,draw)
                dataset='image' if bank=='imagenet50' else 'cifar'
                f=inputs/f'{dataset}_{draw}_{c}.npy'
                if f.exists():np.testing.assert_array_equal(y,np.load(f))
                else:np.save(f,y)
                t=rows[rows.draw.eq(draw)&rows.condition.eq(c)]
                assert len(t)==160 and t.annotation_sha256.eq(digest(f)).all()
                jobs.append(dict(bank=bank,draw=str(draw),condition=c,annotation_sha256=digest(f)))
    assert len(jobs)==38
    jobs.sort(key=lambda j:(j['draw']!='fixed',j['draw'],j['condition'],j['bank']))
    text=json.dumps(jobs,indent=2)+'\n'
    (HERE/'gap_tasks.json').write_text(text)
    (STAGE/'tasks.json').write_text(text)
    # Keep the already queued study untouched. Only the task bounds and output directory change.
    replacements={
        'run.py':[('2026121511','2026121601'),('2026121515','2026121603'),('== 62','== 38'),('62 control','38 control')],
        'pair.sh':[('cov_closer_u_20261215',STAGE.name)],
        'submit.sh':[('0-61%3','2-37%2'),('cov-locked-u','cov-gap-u')]}
    for name,pairs in replacements.items():
        src=(HERE/name).read_text()
        for old,new in pairs:
            assert src.count(old)==1,(name,old)
            src=src.replace(old,new)
        (STAGE/name).write_text(src)
    print('Verified 36 new inputs and two paired fixed human controls shared with the first array.')

if __name__=='__main__':build()
