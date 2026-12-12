"""Four-budget independent native readouts for the complete local CIFAR bank."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from local_cifar import PRIOR, OUT, DATA, BUDGETS, sha

spec=importlib.util.spec_from_file_location('immutable_local_heads',PRIOR/'score.py')
read=importlib.util.module_from_spec(spec);spec.loader.exec_module(read)
CACHE=Path(tempfile.gettempdir())/'hierarchy-coverage-local-native-20261212'


def measure(arm):
    rows,x,test,truth,cases=read.data('cifar')
    parent=arm.split('_')[1]
    order_file=OUT/(arm+'.npy')
    audit=json.loads((OUT/(parent+'_audit.json')).read_text())
    assert sha(order_file)==audit['arms'][arm]['order_sha256'] and audit['unit_replay']==1400
    order=np.load(order_file);base=np.load(DATA/'orders'/(parent+'.npy'))
    ref=read.original_checks('cifar')
    direct=ref[ref.method.eq(parent)].set_index(read.KEY)
    z,ztest=read.unit(x),read.unit(test)
    original=read.nearest_order('cifar',z,ztest,base)
    novel=read.nearest_order('cifar',z,ztest,order)
    nearest=[]
    for (name,draw),(y,ann) in cases.items():
        for b in BUDGETS:
            key=(name,draw,0,b,'one_nn',ann,len(truth))
            expected=100*np.mean(y[original[b]]==truth)
            np.testing.assert_allclose(direct.loc[key].accuracy,expected,atol=1e-6,rtol=0)
            near=100*np.mean(y[novel[b]]==truth)
            nearest.append(dict(method=arm,**dict(zip(read.KEY,key)),accuracy=near,
                            membership_key=read.membership(rows[order[:b]],y[order[:b]])))
    read.save(OUT/(arm+'_nearest.csv'),pd.DataFrame(nearest))
    fit=read.build_fitter('cifar',x,test,truth)
    CACHE.mkdir(exist_ok=True)
    def cached(ids,values):
        key=read.membership(rows[ids],values)
        dest=CACHE/(key+'.json')
        with (CACHE/(key+'.lock')).open('a') as lk:
            fcntl.flock(lk,fcntl.LOCK_EX)
            if not dest.exists():
                value=float(fit(ids,values))
                temp=dest.with_suffix('.tmp')
                temp.write_text(json.dumps(dict(membership_key=key,accuracy=value,seed=0,epochs=300)))
                temp.replace(dest)
            saved=json.loads(dest.read_text());assert saved['membership_key']==key
            return saved['accuracy']
    clean,draw=next(k for k in cases if k[0]=='clean')
    cy,ann=cases[clean,draw]
    replay=cached(base[:100],cy[base[:100]])
    np.testing.assert_allclose(replay,direct.loc[(clean,draw,0,100,'mlp',ann,len(truth))].accuracy,atol=1e-6,rtol=0)
    target=OUT/(arm+'_native.csv')
    records=pd.read_csv(target).to_dict('records') if target.exists() else []
    existing={tuple(r[k] for k in read.KEY):r for r in records}
    for (name,draw),(y,ann) in cases.items():
        for b in read.CENTER:
            ids=order[:b]
            key=(name,draw,0,b,'mlp',ann,len(truth))
            membership_key=read.membership(rows[ids],y[ids])
            if key in existing:
                assert existing[key]['membership_key']==membership_key
                continue
            value=cached(ids,y[ids])
            records.append(dict(method=arm,**dict(zip(read.KEY,key)),membership_key=membership_key,accuracy=value))
            read.save(target,pd.DataFrame(records))
        print(arm,name,'native complete',flush=True)
    (OUT/(arm+'_native_proof.json')).write_text(json.dumps(dict(parent=parent,clean_parent_replay=replay,
        order_sha256=sha(order_file),reference_rows=len(nearest),native_rows=len(records)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm');measure(p.parse_args().arm)
