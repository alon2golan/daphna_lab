"""Retrospective checks of the immediate selector. Hidden labels never enter acquisition."""
import sys
import pandas as pd
import numpy as np
from direction import HERE,inputs,pilot,FIXED
from grid_validation import validation
from transfer_cpu import orders

def audit(b):
    x,test,truth,eligible,y,_,_,near,z,ann=inputs(b)
    val,goal=validation(b,eligible)
    assert b=='imagenet50' or 'cifar100n' in y
    achieved=pd.read_csv(HERE/'immediate_mlp.csv')
    imm=np.load(HERE/f'immediate_orders_{b}.npz')
    fine=np.load(HERE/f'scale_{b}.npz')
    true=y['clean']
    classes=z.shape[1]
    purity=(true[near]==true[:,None]).mean(axis=1)
    frequency=(np.einsum('ij,ij->i',z@(z.T@z),z)*(classes/len(z)))
    results=[]
    for c in ['clean']+(['cifar100n'] if b!='imagenet50' else []):
        known=y[c]
        matched=achieved[achieved.bank.eq(b)&achieved.condition.eq(c)].set_index(['method','budget'])
        sequence={'now3':imm['now3_scalar'],'mix_unit':imm['now3_directed'],'mix_ball':imm['now3_binary'],
                  'directed':imm['now1_directed'],'now1':imm['now1_scalar'],'fine_pc':fine[f'plain_{FIXED[b]}'],
                  **{m:orders(b,c,m) for m in ('maxherding','uherding')}}
        for name,order in sequence.items():
            ids=order[:1400]
            assert len(np.unique(ids))==1400 and ids.min()>=0 and ids.max()<len(x)
            test_sim=test@x[ids].T
            val_sim=val@x[ids].T
            closeness=x[ids]@x[ids].T
            np.fill_diagonal(closeness,-np.inf)
            sums=np.zeros((classes,x.shape[1]),np.float32)
            for n in range(100,1401,100):
                a=ids[:n]
                last=a[-100:]
                ref=matched.loc[name,n]
                assert ref.annotation_sha256==ann[c][1] and ref.membership_key==pilot.membership(eligible[a],known[a])
                owner=a[test_sim[:,:n].argmax(1)]
                assert abs(ref.one_nn-100*(known[owner]==truth).mean())<1e-5
                counts=np.bincount(true[a],minlength=classes)
                nearest_labeled=a[closeness[:n,:n].argmax(1)]
                np.add.at(sums,known[last],x[last])
                means=pilot.unit(sums)
                vproto=val@means.T
                vproto[:,np.linalg.norm(means,axis=1)==0]=-np.inf
                proxy=100*(vproto.argmax(1)==goal).mean()
                results.append(dict(bank=b,condition=c,method=name,budget=n,one_nn=ref.one_nn,mlp=ref.cpu_mlp,
                    known_classes=(counts>0).sum(),n_eff=n*n/(counts@counts),least_group=np.sort(counts)[:classes//5].mean(),
                    ball_purity=purity[a].mean(),recent_purity=purity[last].mean(),density=frequency[a].mean(),
                    nearest_agree=np.mean(true[a]==true[nearest_labeled]),noise=np.mean(known[a]!=true[a]),
                    redundancy=closeness[:n,:n].max(1).mean(),val_cosine=proxy,
                    val_1nn=100*(known[a[val_sim[:,:n].argmax(1)]]==goal).mean()))
    return pd.DataFrame(results)

if __name__=='__main__':
    data=pd.concat([audit(b) for b in FIXED],ignore_index=True)
    assert len(data)==9*14*8 and not data.duplicated(['bank','condition','method','budget']).any()
    data.to_csv(HERE/'class_audit.csv',index=False,float_format='%.7f')
    for b in ['imagenet50','byol','simclr']:
        print(b)
        print(data[(data.bank==b)&(data.condition=='clean')&(data.budget>200)].groupby('method')[
            ['one_nn','mlp','n_eff','recent_purity','density','redundancy','nearest_agree','val_cosine']].mean().round(3))
