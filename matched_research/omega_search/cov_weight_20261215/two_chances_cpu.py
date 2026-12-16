"""Predeclared classifier check for the factorial chance study."""
import sys
import numpy as np
import pandas as pd
from two_chances import NEW, REFS, HERE, BANKS, sequences, sha, cases
from noise_cpu import STEPS
from peer_diversity import KEY, PAIR
from available_neural import CONTROLS


def fit(b,methods):
    import local_check
    local_check.torch.set_num_threads(1)
    assert b in BANKS and set(methods)<=set(NEW)
    seq=sequences(b)
    expected=pd.read_csv(HERE/'two_chances_lock.csv').set_index(['bank','condition','method'])
    def select(bank,c,name,n,eligible,v):
        method=name.removeprefix('chances_')
        a=seq[c+'_'+method]
        assert sha(a)==expected.loc[(bank,c,method),'order_digest']
        return a[:n]
    local_check.run(b,cases(b),['chances_'+m for m in methods],STEPS,external=select)


def report():
    earlier=pd.read_csv(HERE/'available_mlp.csv')
    trials=pd.read_csv(HERE/'two_chances_trials.csv')
    rows=[]
    for b in BANKS:
        for c in cases(b):
            for m in NEW:
                raw=pd.read_csv(HERE/b/'human_cpu'/f'{c}_chances_{m}.csv')
                assert sorted(raw.budget)==STEPS and raw.bank.eq(b).all() and raw.condition.eq(c).all()
                rows.append(raw.assign(method=m))
    new=pd.concat(rows).merge(trials[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
    assert len(new)==96
    full=pd.concat([earlier,new])
    assert len(full)==309 and full.seed.eq(0).all() and full.cpu_mlp.between(0,100).all()
    assert full.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    check=earlier[earlier.method.isin(REFS)].merge(trials,on=PAIR,validate='one_to_one')
    assert len(check)==96
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1.e-6)
    new.to_csv(HERE/'two_chances_mlp.csv',index=False,float_format='%.7f')
    records=[]
    for metric in ('cpu_mlp','one_nn'):
        q=full.pivot(index=KEY,columns='method',values=metric).reset_index()
        q['originals']=q[CONTROLS].max(axis=1)
        for (b,c),g in q.groupby(KEY[:2]):
            assert sorted(g.budget)==STEPS and g[[*REFS,*NEW]].notna().all().all()
            for m in NEW:
                for r in ['originals','fine_pc','maxherding','uherding','published',*REFS]:
                    d=(g[m]-g[r]).round(6)
                    assert d.notna().all()
                    records.append(dict(bank=b,condition=c,method=m,reference=r,metric=metric,
                         limit=1400,n=3,wins=(d>0).sum(),ties=(d==0).sum(),mean_pp=d.mean()))
    f=pd.DataFrame(records)
    f.to_csv(HERE/'two_chances_mlp_summary.csv',index=False,float_format='%.7f')
    d=f[f.reference.eq('originals')]
    print(d.groupby([d.condition.str.rstrip('025'),'metric','method']).agg(
                w=('wins','sum'),n=('n','sum'),mean=('mean_pp','mean')).round(3).to_string())


if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:fit(sys.argv[1],sys.argv[2:] or NEW)
