"""Non-overlapping total-label ranges for the paired classifier dashboards."""
import numpy as np

BUDGETS=list(range(100,2001,100))+list(range(2500,10001,500))
BANDS={
    'U-Herding · CIFAR-100':(2000,6000),
    'Sensitivity · earlier cutoffs':(1400,3000),
}
ALL='100–10,000'

def bands(cuts):
    stops=np.searchsorted(BUDGETS,cuts,side='right')
    assert 0<stops[0]<stops[1]<len(BUDGETS)
    return {f'{BUDGETS[i]:,}–{BUDGETS[j-1]:,}':slice(i,j)
            for i,j in zip([0,*stops],[*stops,len(BUDGETS)])}

RANGES={ALL:slice(None),**bands(next(iter(BANDS.values()))),
        '100–1,400':slice(14),'2,500–10,000':slice(20,None)}

def leaders(valid,actual,cuts,ref):
    """Rank on validation. The observed maximum is a separate descriptive statistic."""
    assert valid.keys()==actual.keys()
    keys=sorted(valid)
    rows=[]
    windows=bands(cuts)
    fixed=max(keys,key=lambda k:np.mean([valid[k][...,s].mean() for s in windows.values()]))
    for band,window in windows.items():
        def averages(d):
            return np.array([d[k][...,window].mean() for k in keys])
        v,t=averages(valid),averages(actual)
        assert np.isfinite(v).all() and np.isfinite(t).all()
        idx,peak=v.argmax(),t.argmax()
        key=keys[idx]
        delta=(actual[key][...,window]-ref[...,window]).round(8)
        rows.append(dict(band=band,choice=key,fixed=fixed,
                         gain_vs_fixed=t[idx]-actual[fixed][...,window].mean(),validation=v[idx],accuracy=t[idx],
                         gain=delta.mean(),wins=int((delta>0).sum()),ties=int((delta==0).sum()),
                         pairs=delta.size,peak=keys[peak],maximum=t[peak],
                         within_01=int((t>=t[peak]-.1-1e-10).sum())))
    return rows
