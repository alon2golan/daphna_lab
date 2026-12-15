"""Paired 1NN results and a separate prototype diagnostic for the 49 original conditions."""
import sys
import pandas as pd
import numpy as np
from noise_report import load_orders,KEY,controls,summarize
from support_mass import HERE, METHODS

def paired(tag,methods):
    t=load_orders(tag,['fine_pc','disagreement',*methods])
    assert t.prototype.between(0,100).all()
    c=controls()
    raw=t.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    q=c.merge(raw.drop(columns='fine_pc'),on=KEY,validate='one_to_one')
    d=pd.read_csv(HERE/'noise_comparison.csv')
    a=d[d.method.eq('disagreement')].merge(t[t.method.eq('disagreement')],
        on=KEY+['annotation_sha256','membership_key','seed','method'],validate='one_to_one')
    assert len(q)==len(a)==980
    np.testing.assert_allclose(a.one_nn_x,a.one_nn_y,atol=1e-6)
    np.testing.assert_allclose(q.set_index(KEY).fine_pc.sort_index(),raw.set_index(KEY).fine_pc.sort_index(),atol=1e-6)
    diag=pd.read_csv(HERE/'head_check.csv')
    joint=diag.merge(t,on=KEY+['method'],validate='one_to_one')
    assert len(joint)==84
    np.testing.assert_allclose(joint.prototype_x,joint.prototype_y,atol=1e-5)
    s=summarize(q,methods+['disagreement'])
    scores=t.pivot(index=KEY,columns='method',values='prototype').reset_index()
    add=[]
    for (b,c),p in scores[scores.budget.le(1400)].groupby(['bank','condition']):
        for m in [*methods,'disagreement']:
            for r in ['fine_pc','disagreement']:
                delta=(p[m]-p[r]).round(6)
                add.append(dict(bank=b,condition=c,method=m,reference=r,wins=delta.gt(0).sum(),
                                ties=delta.eq(0).sum(),mean_pp=delta.mean(),min_pp=delta.min()))
    s=pd.concat([s.assign(metric='one_nn'),pd.DataFrame(add).assign(metric='prototype')])
    t.to_csv(HERE/f'{tag}_raw.csv',index=False,float_format='%.7f')
    s.to_csv(HERE/f'{tag}_scores.csv',index=False,float_format='%.7f')
    s['group']=s.condition.str.replace(r'\d+$','',regex=True)
    chosen=s[((s.metric=='one_nn')&(s.reference=='best3'))|((s.metric=='prototype')&(s.reference=='fine_pc'))]
    print(chosen.groupby(['metric','method','group']).agg({'wins':'sum','mean_pp':'mean'}).unstack().round(2).to_string())
if __name__=='__main__':paired('support_mass',METHODS)
