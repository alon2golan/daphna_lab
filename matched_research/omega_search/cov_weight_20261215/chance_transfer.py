"""Transfer one fixed Poisson share weight to Barlow Twins and MoCo."""
import sys
import hashlib
import numpy as np
import pandas as pd
from cover_chance import HERE,inputs,sha,cover,make_kernel,pilot,angular_orders
from angular import EXTRA
from class_report import stats,KEY,comparisons
from transfer_cpu_report import PAIR


def run(b):
    assert b in EXTRA
    x,_,_,_,y,frozen,_,near,z,_=inputs(b)
    assert 'cifar100n' in y
    k=make_kernel(b,x,frozen,near,z)
    a=cover(k,z,'poisson')
    np.testing.assert_array_equal(cover(k,z,'positive'),angular_orders(b)['positive'])
    assert len(a)==len(np.unique(a))==2000
    np.savez_compressed(HERE/f'chance_transfer_{b}.npz',ids=a)
    print(b,sha(a),flush=True)


def lock():
    t=pd.DataFrame([dict(bank=b,kernel='shared',method='poisson',seed=0,
                         order_digest=sha(np.load(HERE/f'chance_transfer_{b}.npz')['ids'])) for b in EXTRA])
    out=HERE/'chance_transfer_lock.csv'
    blob=t.to_csv(index=False).encode()
    if out.exists():assert out.read_bytes()==blob
    else:out.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def report():
    pins=pd.read_csv(HERE/'chance_transfer_lock.csv')
    rows=[]
    for b in EXTRA:
        x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
        assert 'cifar100n' in y and len(y)==10
        base=angular_orders(b)['positive']
        ids=np.load(HERE/f'chance_transfer_{b}.npz')['ids']
        assert pins[pins.bank.eq(b)].order_digest.item()==sha(ids)
        s=test@x[ids].T
        for n in range(100,2001,100):
            a=ids[:n]
            changes=len(np.setdiff1d(a,base[:n]))
            owner=a[s[:,:n].argmax(axis=1)]
            for c,v in y.items():
                rows.append(dict(bank=b,condition=c,budget=n,kernel='shared',method='poisson',seed=0,
                      annotation_sha256=ann[c][1],membership_key=pilot.membership(eligible[a],v[a]),
                      one_nn=100*np.mean(v[owner]==truth),changed=changes))
    t=pd.DataFrame(rows)
    assert len(t)==400
    prior=pd.read_csv(HERE/'angular_extra_trials.csv').query("method=='positive'")
    j=t.merge(prior,on=KEY+['seed','annotation_sha256'],validate='one_to_one')
    assert len(j)==400
    q=j[KEY+['one_nn_x','one_nn_y']].rename(columns={'one_nn_x':'poisson','one_nn_y':'positive'})
    s=q.merge(comparisons(),on=KEY,validate='one_to_one')
    assert len(s)==400
    out=pd.DataFrame(stats(s,'1NN',['poisson'],['positive','now3','maxherding','uherding','fine_pc','originals',
                        'with_npc','extended','budget_oracle'],[1400,2000]))
    t.to_csv(HERE/'chance_transfer_trials.csv',index=False,float_format='%.7f')
    out.to_csv(HERE/'chance_transfer_summary.csv',index=False,float_format='%.7f')
    print(out.query("limit==1400 and condition=='clean'")[['bank','reference','wins','mean_pp']].round(3).to_string(index=False))


if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='lock':lock()
        elif arg=='report':report()
        else:run(arg)
