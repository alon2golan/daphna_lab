"""Pack two further class-metric and normalization runs with their paired controls."""
import numpy as np
import pandas as pd
from collect import ARCHIVE, HOME, UI, BANKS, BASE, METRIC, NORM, score

def pack():
    data=dict(np.load(UI/'neighbour_extended.npz'))
    main=dict(np.load(UI/'class_metrics.npz'))
    orders=pd.read_csv(HOME.parent/'long_grid/input_checks.csv').set_index(['bank','draw'])
    keys=list(data['repeats'])
    mapping={k:ARCHIVE.get(k,k) for k in [*NORM,*METRIC]}
    new=[k for k in mapping if mapping[k] not in keys]
    assert len(set(mapping.values()))==54 and len(new)==52
    main['repeats']=np.array([mapping[k] for k in new])
    for draw in [1,2]:
        for b in BANKS:
            key=b+str(draw)
            ref=data[key]
            chunks=[]
            for i in range(12):
                values={}
                for path in (HOME/'confirmation'/str(draw)/b).glob(f'*_{i}.npz'):
                    with np.load(path,allow_pickle=False) as table:
                        assert table['order_sha'].item()==orders.loc[(b,draw),'order_sha256']
                        for k in table.files:
                            if k=='order_sha':continue
                            assert k not in values
                            a=table[k]
                            assert a.shape==ref.shape[2:] and a.dtype==np.int16
                            assert (a>=0).all() and (a<=data[b+'_den']).all()
                            values[k]=a
                assert set(values)==set(mapping)
                for k in BASE.values():
                    np.testing.assert_allclose(values[next(n for n,v in ARCHIVE.items() if v==k)],ref[keys.index(k),i],atol=1,rtol=0)
                chunks.append(np.stack([values[k] for k in new]))
            main[key]=np.stack(chunks,axis=1)
            data[key]=np.concatenate([data[key],main[key]])
    data['repeats']=np.concatenate([data['repeats'],main['repeats']])
    rows=[]
    for case in ('clean','sym','human'):
        one,two=[score(data,d,case,1) for d in (1,2)]
        for k in new:
            m=mapping[k]
            ref=BASE[k.split('_')[1]]
            a=((one[m]-one[ref])+(two[m]-two[ref]))/2
            rows.append(dict(case=case,method=m,ref=ref,wins=int((a.round(7)>0).sum()),n=a.size,mean_pp=a.mean()))
    t=pd.DataFrame(rows)
    print(t[t.method.str.contains('prec0|_cov$|^no_unit$')].round(4).to_string(index=False))
    t.to_csv(HOME/'repeat_summary.csv',index=False)
    np.savez_compressed(UI/'class_metrics.npz',**main)

if __name__=='__main__':pack()
