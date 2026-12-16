"""Paired accuracy intervals for one preselected rule on the fixed mix."""
import pandas as pd
from chance_intervals import run
from peer_diversity import HERE, BANKS, history


def compute(study, rule, orders):
    methods=[rule,'instantf']
    t=pd.read_csv(HERE/f'{study}_trials.csv')
    records=[r for b in BANKS for r in run(b,(t,{m:orders(b,m) for m in methods},methods))]
    results=pd.DataFrame(records)
    assert len(results)==15
    summary=pd.concat([pd.read_csv(HERE/f'{study}_{s}.csv') for s in ('summary','delta')])
    for r in results.itertuples():
        ref='originals' if r.reference=='reselected' else r.reference
        point=summary[summary.bank.eq(r.bank)&summary.condition.eq(r.condition)&summary.method.eq(rule)
                      &summary.reference.eq(ref)&summary.limit.eq(1400)].drop_duplicates()
        assert point.wins.item()==r.wins and abs(point.mean_pp.item()-r.gain)<1.e-6
    results.insert(2,'method',rule)
    results.to_csv(HERE/f'{study}_intervals.csv',index=False,float_format='%.7f')
    print(results[~results.reference.eq('originals')].round(3).to_string(index=False))


if __name__=='__main__':compute('peer_diversity','agree_pair',history)
