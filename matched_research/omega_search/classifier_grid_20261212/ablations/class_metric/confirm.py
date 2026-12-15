"""Replay the complete class-metric and unit grid on both pre-existing independent label draws."""
import hashlib
from pathlib import Path
import csv
import numpy as np
from experiment import HOME,ROOT,Data,BANKS,ALL,arr,local,read,validated,get,save,torch,normalization
from class_rules import metric
from schema import METRIC,NORM


def orders_and_labels(bank,draw,el,y):
    m=read(ROOT.parent/f'{bank}.json')
    draw_info=read(ROOT.parent/'repeats.json')[bank][str(draw)]
    orders=np.stack([*[np.random.default_rng(i+10*draw).permutation(len(el))[:10000] for i in range(10)],
                     get(bank,'maxherding'),get(bank,'probcover')]).astype(np.int64)
    sha=hashlib.sha256(orders.tobytes()).hexdigest()
    with (ROOT/'input_checks.csv').open() as f:
        assert [item['order_sha256'] for item in csv.DictReader(f)
                if item['bank']==bank and int(item['draw'])==draw]==[sha]
    fixed=np.load(HOME/'cache'/bank/'common.npz')
    np.testing.assert_array_equal(orders[10:],fixed['orders'][10:])
    obs={}
    for case in m['cases']:
        if case.startswith('sym'):
            path,pin=draw_info[case]
            obs[case]=arr(local(Path(path)),pin)[el]
        else:
            obs[case]=y[case]
    labels=np.stack([obs[c][orders] for c in m['cases']],axis=1)
    for i,c in enumerate(m['cases']):
        if not c.startswith('sym'):
            np.testing.assert_array_equal(labels[10:,i],fixed['labels'][10:,i])
    return orders,labels,sha


def run():
    torch.set_num_threads(4)
    configs={}
    for bank in BANKS:
        # Validates complete clean and fixed human vectors before any subsetting.
        x,_,_,el,y,q,truth=validated(bank)
        saved=np.load(HOME/'cache'/bank/'common.npz')
        np.testing.assert_array_equal(saved['target'][-len(truth):],truth)
        for draw in (1,2):
            configs[bank,draw]=orders_and_labels(bank,draw,el,y)
            print('Verified',bank,draw,configs[bank,draw][2],flush=True)
        del x,q
    for draw in (1,2):
        for bank in BANKS:
            for head in ('L','G'):
                for kind,inp in [('metric','unit'),('norm','unit'),('norm','raw')]:
                    d=Data(bank,head,inp)
                    d.orders,d.y,d.order_sha=configs[bank,draw]
                    expected={k for k in (METRIC if kind=='metric' else NORM)
                              if k.startswith(f'metric_{head}_' if kind=='metric' else f'nrm_{head}_{inp}_')}
                    for i in [10,11,*range(10)]:
                        filename=f'{kind}_{head}_{inp}_{i}.npz'
                        dest=HOME/'confirmation'/str(draw)/bank/filename
                        if dest.exists():
                            with np.load(dest) as old:
                                assert set(old.files)==expected|{'order_sha'} and old['order_sha'].item()==d.order_sha
                            continue
                        out=(metric if kind=='metric' else normalization)(d,i)
                        assert out.keys()==expected
                        for k,val in out.items():
                            assert val.shape==(d.y.shape[1],len(ALL),2)
                            assert (val>=0).all() and (val<=np.array([d.nv,len(d.target)-d.nv])).all()
                        if i>=10:
                            with np.load(HOME/'counts'/bank/filename) as previous:
                                fixed=[0] if bank=='imagenet50' else [0,5]
                                for k,val in out.items():
                                    np.testing.assert_allclose(val[fixed],previous[k][fixed],rtol=0,atol=1)
                                    val[fixed]=previous[k][fixed]
                        save(dest,**out,order_sha=d.order_sha)
                        print('Saved',draw,bank,filename,len(out),flush=True)
    print('Complete',flush=True)


if __name__=='__main__':
    run()
