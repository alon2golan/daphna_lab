"""Extract only prior, identical cells. Keep validation and test in distinct files."""
import numpy as np
from design import HOME,BANKS,ARCHIVE,PIN
from pathlib import Path

def export():
    archive=HOME.parents[4]/'vast_herding_dashboard_20261120/neighbour_extended.npz'
    refs={'local13':'k13_a0.25','global':'k0_a0.25','reg13':'reg0.75_a1.25',
          'reg50':'joint50_l0.5_a0.75','reg100':'joint100_l0.5_a0.75','global04':'k0_a0.4'}
    with np.load(archive,allow_pickle=False) as f:
        for bank in BANKS:
            for folder,draw,j in [('validation',0,0),('test0',0,1),('test1',1,1),('test2',2,1)]:
                names=f['repeats' if draw else 'keys'].tolist()
                a=f[bank+str(draw)]
                values={k:a[names.index(prev),:,:,:20,j] for k,prev in {**refs,**ARCHIVE}.items() if prev in names}
                if not draw:assert len(values)==12
                p=HOME/'prior'/folder
                p.mkdir(exist_ok=True,parents=True)
                np.savez_compressed(p/(bank+'.npz'),pin=PIN,**values)
                print(bank,folder,len(values))

if __name__=='__main__':export()
