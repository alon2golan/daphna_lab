"""Include both projection rules in the family of simultaneous intervals."""
import numpy as np
import pandas as pd
from chance_intervals import run, BANKS
from view_family import evaluate
from view_split import HERE, screen, history


def intervals():
    evaluate(include_split=True)
    t=pd.read_csv(HERE/'view_split_trials.csv')
    m=screen.choice()
    table=[]
    for b in BANKS:
        methods=[m,'instantf']
        paths={k:history(b,k) for k in methods}
        table.extend(run(b,(t,paths,methods)))
    d=pd.DataFrame(table)
    assert len(d)==15
    s=pd.concat([pd.read_csv(HERE/f'view_split_{stem}.csv') for stem in ['summary','delta']])
    q=s[(s.method==m)&(s.limit==1400)]
    matched=d.merge(q,on=['bank','condition','reference'],validate='one_to_one')
    assert len(matched)==10
    np.testing.assert_allclose(matched.gain,matched.mean_pp,atol=1.e-6)
    np.testing.assert_array_equal(matched.wins_x,matched.wins_y)
    d.to_csv(HERE/'view_split_intervals.csv',index=False,float_format='%.7f')
    print(d[d.condition.eq('clean')].round(3).to_string(index=False))


if __name__=='__main__':intervals()
