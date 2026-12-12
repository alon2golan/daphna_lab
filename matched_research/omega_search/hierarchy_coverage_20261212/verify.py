"""Independent on-disk audit of acquisitions, score cells and strongest-core deltas."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from status import check, ARMS
from analysis import HERE, PRIOR, CORE, KEY

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    assert check()
    for bank in ['simclr','imagenet50','local_cifar']:
        folder=HERE/bank;local=bank=='local_cifar'
        tree=json.loads((folder/'tree.json').read_text())
        assert sha(folder/'tree.npz')==tree['tree_sha256']
        max_eligible=45000 if bank!='imagenet50' else 57847
        parents={}
        for name in ['maxherding','probcover']:
            audit=json.loads((folder/(name+'_audit.json')).read_text())
            assert audit['unit_replay']==1400
            if local:
                parent=folder/(name+'_parent.npy')
                assert sha(parent)==audit['parent_sha256']
                unit=np.load(parent)
            else:
                refaudit=json.loads((PRIOR/bank/'order_audit.json').read_text())
                for key in ['kernel_sha256','feature_sha256','ball_sha256','eligible_sha256','n','classes']:
                    assert audit['source'][key]==refaudit[key]
                parent=folder/'orders'/(name+'.npz')
                assert sha(parent)==audit['parent']['sha256']
                with np.load(parent) as f:unit=f['local']
            assert len(unit)==len(np.unique(unit))==1400
            parents[name]=sha(parent)
            selected={}
            for mode in ['multi','single']:
                arm=mode+'_'+name;info=audit['arms'][arm]
                if local:
                    path=folder/(arm+'.npy')
                    assert sha(path)==info['order_sha256']
                    h=np.load(path)
                else:
                    path=folder/'orders'/(arm+'.npz')
                    assert sha(path)==info['sha256']
                    with np.load(path) as f:h=f['local'];assert len(np.unique(f['rows']))==1400
                assert h[0]==unit[0] and len(np.unique(h))==1400 and min(h)>=0 and max(h)<max_eligible
                for budget in range(100,1401,100):
                    assert len(np.intersect1d(h[:budget],unit[:budget]))==info['overlap_parent'][str(budget)]
                selected[mode]=h
            for budget in range(100,1401,100):
                assert len(np.intersect1d(selected['multi'][:budget],selected['single'][:budget]))==audit['overlap_multi_single'][str(budget)]
            if bank!='imagenet50':np.testing.assert_array_equal(selected['multi'][:100],selected['single'][:100])
        if local:
            originals=pd.concat([pd.read_csv(PRIOR/'portable_full'/f) for f in ['native.csv','nearest.csv']])
        else:
            base=pd.read_csv(PRIOR/'accuracy.csv')
            originals=base[base.bank.eq(bank)].melt(id_vars=['condition','budget','seed','annotation_sha256','method'],
                       value_vars=['mlp','one_nn'],var_name='metric',value_name='accuracy').dropna(subset=['accuracy'])
        cores=originals[originals.method.isin(CORE)].pivot(index=KEY,columns='method',values='accuracy')
        pairs=pd.read_csv(folder/'paired.csv')
        joint=pairs[pairs.reference.eq('strongest_three')]
        assert set(joint.arm)==ARMS
        for _,rows in joint.groupby('arm'):
            vals=rows.set_index(KEY)
            refs=cores.loc[vals.index,list(CORE)]
            assert not refs.isna().any().any()
            np.testing.assert_allclose(vals.ref_accuracy,refs.max(axis=1),rtol=0,atol=1e-6)
            np.testing.assert_allclose(vals.accuracy-vals.ref_accuracy,vals.delta_pp,rtol=0,atol=1e-6)
            count=2500 if bank=='imagenet50' else 10000
            correct=vals.accuracy*count/100
            np.testing.assert_allclose(correct,np.rint(correct),rtol=0,atol=1e-4)
        data=dict(bank=bank,tree_sha256=tree['tree_sha256'],unit_parent_order_files=parents,
            native=int(joint.metric.eq('mlp').sum()),one_nn=int(joint.metric.eq('one_nn').sum()),
            paired_sha256=sha(folder/'paired.csv'),source=sha(PRIOR/'accuracy.csv') if not local else
                  {n:sha(PRIOR/'portable_full'/n) for n in ['native.csv','nearest.csv']})
        (folder/'verification.json').write_text(json.dumps(data,indent=2)+'\n')
        print(bank,'verified',data['native'],data['one_nn'],flush=True)


if __name__=='__main__':main()
