"""One row for every measured condition and reference. Never pool human and synthetic labels."""
import pandas as pd
import numpy as np
from class_report import comparisons
from noise_report import KEY,HERE
from transfer_cpu_report import PAIR

ARMS=['disagreement','missing_class','two_limit','risk','free','half','count',
      'territory','inside','outside','separated','pc_target','pc_outside']
REFS=['originals','maxherding','uherding','published','fine_pc','previous_pc','npc',
      'disagreement','missing_class','two_limit','with_npc','extended']


def data():
    def read(name):
        return pd.concat([pd.read_csv(HERE/f'{s}_{name}.csv') for s in ('revisit','guard','limit')])
    raw=read('trials')
    mlp=read('mlp')
    assert len(raw)==5140 and len(mlp)==231
    assert raw.seed.eq(0).all() and mlp.seed.eq(0).all()
    assert raw.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    head=mlp[~mlp.method.isin(['maxherding','uherding'])]
    joined=head.merge(raw,on=PAIR,validate='one_to_one')
    assert len(joined)==len(head)==183
    np.testing.assert_allclose(joined.one_nn_x,joined.one_nn_y,atol=1e-6)
    base=comparisons()
    want=['originals','maxherding','uherding','published','fine_pc','npc','with_npc','extended']
    q=raw.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    q=q.merge(base[KEY+want],on=KEY,suffixes=('','_ref'),validate='one_to_one')
    np.testing.assert_allclose(q.fine_pc,q.fine_pc_ref,atol=1e-6)
    h=mlp.pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    assert len(q)==580 and len(h)==24
    for d in [q,h]:
        d['originals']=d[[k for k in ['originals','maxherding','uherding','fine_pc','previous_pc'] if k in d]].max(axis=1)
    q['with_npc']=q[['originals','npc']].max(axis=1)
    q['extended']=q[['extended','originals']].max(axis=1)
    return q,h


def main():
    q,h=data()
    output=[]
    for head,frame,cap in [('1NN',q,1400),('1NN',q,2000),('MLP',h,1400)]:
        for (b,c),g in frame[frame.budget.le(cap)].groupby(KEY[:2]):
            for m in ARMS:
                if m not in g or g[m].isna().all():
                    continue
                assert g[m].notna().all()
                for r in REFS:
                    if r==m or r not in g or g[r].isna().any():
                        continue
                    d=(g[m]-g[r]).round(6)
                    output.append(dict(bank=b,condition=c,metric=head,limit=cap,method=m,reference=r,
                                  wins=d.gt(0).sum(),ties=d.eq(0).sum(),n=len(d),mean_pp=d.mean()))
    t=pd.DataFrame(output)
    t.to_csv(HERE/'revisit_comparisons.csv',index=False,float_format='%.7f')
    a=t[t.limit.eq(1400)&t.reference.eq('originals')].copy()
    a['group']=a.condition.str.replace(r'\d+$','',regex=True)
    p=a.groupby(['metric','group','method']).agg({'wins':'sum','n':'sum','mean_pp':'mean'})
    print(p.loc[('1NN','sym')].round(2))
    print(p.loc[('MLP','sym')].round(2))
    print(p.loc[('1NN','cifar100n')].round(2))


if __name__=='__main__':
    main()
