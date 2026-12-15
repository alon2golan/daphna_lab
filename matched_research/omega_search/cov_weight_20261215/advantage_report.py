"""Compare the local representative weight against each unmodified parent."""
import numpy as np
import pandas as pd
from peer_advantage import METHODS,BANKS,HERE
from noise_report import controls,KEY

def report(tag='advantage',methods=METHODS):
    d=pd.concat([pd.read_csv(HERE/f'{tag}_{b}.csv') for b in BANKS],ignore_index=True)
    assert d.seed.eq(0).all() and d.one_nn.between(0,100).all()
    src=controls()
    raw=d.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    q=src.merge(raw,on=KEY,validate='one_to_one',suffixes=('_archive',''))
    assert len(raw)==len(q)==580 and raw.notna().all().all()
    for m in ('maxherding','fine_pc'):
        np.testing.assert_allclose(q[m],q[m+'_archive'],atol=1e-5)
    for b in BANKS:
        z=np.load(HERE/f'{tag}_{b}.npz')
        for m in methods:
            ids=z[m]
            assert len(np.unique(ids))==len(ids)==2000 and ids.min()>=0 and ids.max()<(57847 if b=='imagenet50' else 45000)
            base=z['maxherding' if m.startswith('mh_') else 'fine_pc']
            if not m.startswith('pc_'):np.testing.assert_array_equal(ids[:100],base[:100])
            g=d[d.bank.eq(b)&d.method.eq(m)]
            for n,t in g.groupby('budget'):
                assert t.changed.eq(len(np.setdiff1d(ids[:n],base[:n]))).all()
    ref=pd.read_csv(HERE/'support_mass_raw.csv').query('method=="fine_pc"')
    joined=d.merge(ref[KEY+['annotation_sha256','seed','membership_key']],on=KEY+['annotation_sha256','seed'],validate='many_to_one')
    assert len(joined)==len(d)==580*(len(methods)+2)
    assert joined.query('method=="fine_pc"').eval('membership_key_x==membership_key_y').all()
    rows=[]
    for (b,c),s in q[q.budget.le(1400)].groupby(['bank','condition']):
        for m in methods:
            for r in ['fine_pc','maxherding','uherding','best3','all','npc','combined']:
                delta=(s[m]-s[r]).round(6)
                assert len(delta)==14 and delta.notna().all()
                rows.append(dict(bank=b,condition=c,method=m,reference=r,wins=delta.gt(0).sum(),
                                 ties=delta.eq(0).sum(),mean_pp=delta.mean()))
    scores=pd.DataFrame(rows)
    d.to_csv(HERE/f'{tag}_raw.csv',index=False,float_format='%.7f')
    scores.to_csv(HERE/f'{tag}_scores.csv',index=False,float_format='%.7f')
    scores['group']=scores.condition.str.replace(r'\d+$','',regex=True)
    print(scores[scores.reference.eq('best3')].groupby(['method','group']).agg({'wins':'sum','mean_pp':'mean'}).unstack().round(2).to_string())
if __name__=='__main__':report()
