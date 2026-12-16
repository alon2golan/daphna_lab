"""Valuation on the unused training split. The split was used for earlier radius comparisons."""
import sys
import numpy as np
import pandas as pd
from direction_interval import HERE,FIXED,RADII,inputs,pilot,original,ref_frame
from noise_report import KEY
from grid_validation import validation,radii

def run(b):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    val,goal=validation(b,eligible)
    assert len(val)==len(goal)==(6427 if b=='imagenet50' else 5000)
    imm=np.load(HERE/f'immediate_orders_{b}.npz')
    grid=np.load(HERE/f'scale_{b}.npz')
    raw=pd.read_csv(HERE/f'immediate_scores_{b}.csv')
    scale=pd.read_csv(HERE/f'scale_scores_{b}.csv')
    refs=ref_frame(b)
    records=[]
    def measure(tag,ids,expected,conditions):
        assert len(np.unique(ids[:1400]))==1400 and ids[:1400].min()>=0 and ids[:1400].max()<len(x)
        sim=val@x[ids[:1400]].T
        simtest=test@x[ids[:1400]].T
        ref=expected.set_index(['condition','budget'])
        for n in range(100,1401,100):
            owner=ids[sim[:,:n].argmax(axis=1)]
            verify=ids[simtest[:,:n].argmax(axis=1)]
            for c in conditions:
                v=y[c]
                key=pilot.membership(eligible[ids[:n]],v[ids[:n]])
                row=ref.loc[c,n]
                assert row.seed==0 and row.membership_key==key and row.annotation_sha256==ann[c][1]
                assert abs(row.one_nn-100*np.mean(v[verify]==truth))<1e-5
                records.append(dict(bank=b,condition=c,budget=n,method=tag,seed=0,images=len(val),
                    membership_key=key,annotation_sha256=ann[c][1],one_nn=100*np.mean(v[owner]==goal)))
    for tag in ['now3','now1']:
        for m in ['binary','directed','scalar']:
            measure(tag+'_'+m,imm[tag+'_'+m],raw[raw.method.eq(m)&raw.geometry.eq(tag)],y)
    for r in radii(b):
        measure(f'pc{r}',grid[f'plain_{r}'],scale[scale.method.eq('plain')&scale.radius.eq(r)],y)
    for m in ['probcover','maxherding','uherding']:
        groups={}
        for c in y:
            ids=original(b,c,m,eligible)[:1400]
            groups.setdefault(tuple(ids),[]).append(c)
        for key,conditions in groups.items():
            measure(m,np.asarray(key),refs[refs.method.eq(m)],conditions)
    frame=pd.DataFrame(records)
    assert len(frame)==len(y)*16*14 and not frame.duplicated(KEY+['method']).any()
    frame.to_csv(HERE/f'immediate_val_{b}.csv',index=False,float_format='%.8f')
    print(b,len(frame),'verified',flush=True)

def report():
    data=pd.concat([pd.read_csv(HERE/f'immediate_val_{b}.csv') for b in FIXED],ignore_index=True)
    assert len(data)==49*16*14 and data.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    a=data.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    assert len(a)==686 and a.notna().sum(axis=1).eq(19).all()
    for name,r in [('pc',RADII),('fine_pc',FIXED)]:
        a[name]=[a.at[i,'pc'+str(r[b])] for i,b in a.bank.items()]
    a['grid_max']=a[['pc'+str(i) for b in ['byol','imagenet50'] for i in radii(b)]].max(axis=1)
    a['best3']=a[['maxherding','uherding','probcover','pc','fine_pc']].max(axis=1,skipna=False)
    a=a[KEY+['maxherding','uherding','probcover','pc','fine_pc','best3','grid_max',
             *[tag+'_'+m for tag in ['now1','now3'] for m in ['binary','directed','scalar']]]]
    assert a.notna().all().all()
    a.to_csv(HERE/'immediate_val.csv',index=False,float_format='%.8f')
    s=a[a.condition=='clean']
    for tag in ('now3','now1'):
        d=s[tag+'_scalar']-s[['best3',tag+'_binary']].max(axis=1)
        print(tag,d.groupby(s.bank).agg(['mean',lambda x:(x.round(6)>0).sum()]).round(3))

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':report()
        else:run(b)
