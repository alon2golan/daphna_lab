"""Train the same 300-epoch head on the locked within-batch and three-ball control histories."""
import sys
import numpy as np
import pandas as pd
from direction_cpu import cases,STEPS,PAIR,membership,HERE,FIXED
from noise_report import KEY

ARMS={'now3':('now3','scalar'),'now1':('now1','scalar'),
      'mix_unit':('now3','directed'),'mix_ball':('now3','binary')}
def source(b):
    raw=pd.read_csv(HERE/f'immediate_scores_{b}.csv')
    eligible=raw[raw.condition.isin(cases(b))&raw.budget.isin(STEPS)]
    t=pd.concat([eligible[eligible.method.eq(rule)&eligible.geometry.eq(tag)].assign(method='imm_'+name)
                 for name,(tag,rule) in ARMS.items()])
    assert len(t)==len(ARMS)*len(cases(b))*14 and not t.duplicated(KEY+['method']).any()
    return t

def fit(b):
    import local_check
    local_check.torch.set_num_threads(1)
    paths=np.load(HERE/f'immediate_orders_{b}.npz')
    lookup=source(b).set_index(['condition','method','budget'])
    def select(bank,c,name,n,eligible,y):
        tag,rule=ARMS[name.removeprefix('imm_')]
        ids=paths[tag+'_'+rule][:n]
        assert bank==b and len(np.unique(ids))==len(ids)==n
        assert lookup.loc[c,name,n].membership_key==membership(eligible[ids],y[ids])
        return ids
    local_check.run(b,cases(b),['imm_'+m for m in ARMS],STEPS,external=select)

def report():
    rows=[]
    for b in FIXED:
        obs=pd.concat([pd.read_csv(HERE/b/'human_cpu'/f'{c}_imm_{m}.csv') for c in cases(b) for m in ARMS])
        raw=source(b)
        pairs=obs.merge(raw[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
        assert len(pairs)==len(obs)==len(raw)
        pairs.method=pairs.method.str.removeprefix('imm_')
        rows.append(pairs)
    controls=pd.read_csv(HERE/'direction_mlp.csv')
    ref=['maxherding','uherding','pc','fine_pc','directed','directed_scalar']
    t=pd.concat([controls[controls.method.isin(ref)],*rows],ignore_index=True)
    assert len(t)==126*10 and t.groupby(KEY).method.nunique().eq(10).all()
    assert t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all() and t.seed.eq(0).all()
    assert t.cpu_mlp.between(0,100).all()
    t.to_csv(HERE/'immediate_mlp.csv',index=False,float_format='%.7f')
    p=t.pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    for m in ('now1','now3'):
        d=p[m]-p[ref[:4]+(['mix_ball'] if m=='now3' else [])].max(axis=1)
        print(m,d.groupby([p.bank,p.condition]).agg(['mean',lambda x:(x.round(6)>0).sum()]).round(2))
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':report()
        else:fit(b)
