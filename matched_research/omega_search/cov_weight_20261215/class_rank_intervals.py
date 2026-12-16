"""Keep the complete trajectory of every resampled image and reselect the baseline."""
import pandas as pd

from chance_intervals import run
from consensus_cpu import history as original
from consensus import HERE, BANKS, cases
from class_rank import history


def main():
    t=pd.read_csv(HERE/'class_rank_trials.csv')
    records=[]
    for b in BANKS:
        paths={(c,m):fn(b,c,m) for c in cases(b)
               for m,fn in [('rank_only',history),('calibrated',original)]}
        records.extend(run(b,(t,paths,['rank_only','calibrated'])))
    results=pd.DataFrame(records)
    assert len(results)==15
    summary=pd.read_csv(HERE/'class_rank_one_nn_summary.csv')
    for r in results.itertuples():
        ref='originals' if r.reference=='reselected' else r.reference
        point=summary[summary.bank.eq(r.bank)&summary.condition.eq(r.condition)&summary.method.eq('rank_only')
                      &summary.reference.eq(ref)&summary.limit.eq(1400)]
        assert point.wins.item()==r.wins and abs(point.mean_pp.item()-r.gain)<1.e-6
    results.to_csv(HERE/'class_rank_intervals.csv',index=False,float_format='%.7f')
    print(results[~results.reference.eq('originals')].round(3).to_string(index=False))


if __name__=='__main__':main()
