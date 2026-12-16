"""Audit the moved orders against the fully matched batch controls."""
import sys
import numpy as np
import pandas as pd
from immediate_radii import SCHEDULES
from pool_radius_score import run,summarize,FIXED,HERE,KEY

def report():
    raw=pd.concat([pd.read_csv(HERE/f'moved_scores_{bank}.csv') for bank in FIXED],ignore_index=True)
    for schedule,tag in [('nowvalid','direction_valid'),('nowfine','direction')]:
        old=pd.read_csv(HERE/f'{tag}_raw.csv')
        for name,m in [('pc','binary'),('directed','directed')]:
            base=old[old.method.eq(name)]
            new=raw[raw.geometry.eq(schedule)&raw.method.eq(m)]
            match=base.merge(new,on=KEY+['seed','annotation_sha256','membership_key'],validate='one_to_one')
            assert len(match)==980
            np.testing.assert_allclose(match.one_nn_x,match.one_nn_y,atol=1e-6)
    summarize('moved',raw,SCHEDULES)

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':report()
        else:run(b,'moved',SCHEDULES,'moved_orders','moved_scores')
