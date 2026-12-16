"""Paired 1NN intervals with the benchmark chosen again for every draw."""
import pandas as pd
from chance_intervals import run
from view_volume import HERE, ARMS, BANKS, history


def check():
    t = pd.read_csv(HERE/'view_volume_trials.csv')
    records = []
    for b in BANKS:
        for method in ARMS[1:]:
            methods = [method, 'instantf']
            paths = {m:history(b,m) for m in methods}
            for r in run(b, (t,paths,methods)):
                records.append(dict(method=method, **r))
    summary = pd.concat([pd.read_csv(HERE/f'view_volume_{k}.csv') for k in ['summary','delta']])
    frame = pd.DataFrame(records)
    assert len(frame)==30
    for r in frame.itertuples():
        ref = 'originals' if r.reference=='reselected' else r.reference
        rec = summary[(summary.bank==r.bank)&(summary.condition==r.condition)&(summary.method==r.method)
                      &(summary.reference==ref)&(summary.limit==1400)]
        assert r.wins==rec.wins.item() and abs(r.gain-rec.mean_pp.item())<1.e-6
    frame.to_csv(HERE/'view_intervals.csv',index=False,float_format='%.7f')
    print(frame.query("condition=='clean' and reference!='originals'").round(3).to_string(index=False))


if __name__=='__main__':
    check()
