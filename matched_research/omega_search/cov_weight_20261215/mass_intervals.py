"""Estimate the mean gain including reference reselection within paired test-image draws."""
import pandas as pd
from mass_shrink import HERE,history,screen,BANKS
from chance_intervals import run


if __name__=='__main__':
    t=pd.read_csv(HERE/'mass_shrink_trials.csv')
    methods=[screen.choice(),'now3']
    records=[]
    for b in BANKS:
        records.extend(run(b,(t,{m:history(b,m) for m in methods},methods)))
    table=pd.DataFrame(records)
    assert len(table)==15
    table.to_csv(HERE/'mass_intervals.csv',index=False,float_format='%.7f')
    print(table[table.condition.eq('clean')].round(3).to_string(index=False))
