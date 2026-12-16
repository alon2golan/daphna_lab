"""Retrospective profiles of already frozen selections on training features."""
import pandas as pd
import numpy as np
from consensus_cpu import published,history
from consensus import HERE,inputs,pilot,BANKS,cases,STORE
from transfer_cpu import orders
from angular import orders as shells

def run(b):
    x,_,_,e,y,_,_,near,z,_=inputs(b)
    log=pd.read_csv(HERE/'consensus_lock.csv')
    out=[]
    for c in cases(b):
        paths={'maxherding':orders(b,c,'maxherding')[:1400],
               'uherding':orders(b,c,'uherding')[:1400],
               'published':published(b,c,e,y[c]),
               'positive':shells(b)['positive'][:1400],
               'unit':np.load(HERE/f'immediate_orders_{b}.npz')['now3_directed'][:1400],
               'calibrated':history(b,c,'calibrated')[:1400],
               'consensus':history(b,c,'consensus')[:1400]}
        measured=pd.read_csv(HERE/'consensus_readouts.csv')
        for name,a in paths.items():
            key={'unit':'mix_unit'}.get(name,name)
            f=measured[measured.method.eq(key)&measured.bank.eq(b)&measured.condition.eq(c)].set_index('budget')
            sim=x@x[a].T
            local=np.stack([np.einsum('ij,ij->i',x[a],x[near[a,k]])
                            for k in range(near.shape[1])]).mean(0)
            for n in range(100,1401,100):
                block=a[n-100:n]
                assert pilot.membership(e[a[:n]],y[c][a[:n]])==f.loc[n].membership_key
                counts=np.bincount(y[c][a[:n]],minlength=z.shape[1])
                # Cross-profile all methods on the SAME earlier consensus fit. Exclude overlapping training members.
                mask=~np.isin(block,paths['consensus'][:n-100])
                take=block[mask]
                u=np.nan
                if n>100 and len(take):
                    pin=log[log.bank.eq(b)&log.condition.eq(c)&log.method.eq('consensus')&log.budget.eq(n-100)].iloc[0]
                    with np.load(STORE/b/(pin.membership_key+'.npz')) as fit:
                        u=fit['margin'][take].mean()
                out.append(dict(bank=b,condition=c,method=name,budget=n,classes=(counts>0).sum(),
                    imbalance=counts.std()/counts.mean(),local=local[n-100:n].mean(),
                    prior=sim[block,:n-100].max(1).mean() if n>100 else np.nan,
                    radius=sim[:,:n].max(1).mean(),margin_u=u,candidates=len(take),
                    one_nn=f.loc[n].one_nn,cpu_mlp=f.loc[n].cpu_mlp))
    return out


if __name__=='__main__':
    t=pd.DataFrame([r for b in BANKS for r in run(b)])
    assert len(t)==490
    t.to_csv(HERE/'selection_profile.csv',index=False,float_format='%.7f')
    cols=['imbalance','local','prior','radius','margin_u','one_nn','cpu_mlp']
    print(t.query("condition=='clean' and budget>400").groupby(['bank','method'])[cols].mean().round(3).to_string())
