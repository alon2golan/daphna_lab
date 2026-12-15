"""Post-selection diagnostics only. No clean labels available to acquisition."""
import sys
import numpy as np
import pandas as pd
from noise_cpu import HERE, FIXED, orders, membership
from links import inputs

def run(b):
    x,test,truth,eligible,y,_,_,near,z,ann=inputs(b)
    f=pd.read_csv(HERE/'noise_mlp.csv')
    f=f[f.bank.eq(b)]
    parent=np.load(HERE/f'scale_{b}.npz')[f'plain_{FIXED[b]}']
    data=[]
    for (c,m),part in f.groupby(['condition','method']):
        if m=='fine_pc':ids=parent
        elif m in ('disagreement','smooth'):
            source='noise_fixed' if m=='disagreement' else 'noise_radius'
            ids=np.load(HERE/f'{source}_{b}.npz')[c+'_'+m]
        else:ids=orders(b,c,m)
        ids=ids[:1400]
        a=y[c][ids]
        actual=y['clean'][ids]
        width=100 if b!='imagenet50' else 50
        sim=test@x[ids].T
        gram=x[ids]@x[ids].T
        for row in part.itertuples():
            n=row.budget
            assert row.membership_key==membership(eligible[ids[:n]],a[:n]) and row.annotation_sha256==ann[c][1]
            adj=gram[:n,:n].copy()
            np.fill_diagonal(adj,-np.inf)
            rep=adj.argmax(1)
            inc=adj>1-(FIXED[b]/1000)**2/2
            diff=a[:n]!=a[rep]
            conflict=inc & (a[:n,None]!=a[None,:n])
            votes=sim[:,:n].argmax(axis=1)
            coverage=(sim[:,:n].max(1)>1-(FIXED[b]/1000)**2/2).mean()
            expected=100*(a[votes]==truth).mean()
            np.testing.assert_allclose(row.one_nn,expected,atol=1e-6)
            mass=np.bincount(actual[:n],minlength=width)/n
            trusted=actual[:n]==a[:n]
            counts=np.bincount(actual[:n][trusted],minlength=width)
            raw=np.eye(width)[a[:n]]
            # Multiplying by a common scale has no effect on either classifier.
            g=gram[:n,:n]
            w=np.linalg.solve(g+np.eye(n,dtype=float)*.1,raw)
            ridge=100*((sim[:,:n]@w).argmax(axis=1)==truth).mean()
            centers=raw.T@x[ids[:n]]
            proto=100*((test@centers.T/np.maximum(np.linalg.norm(centers,axis=1),1e-9)).argmax(axis=1)==truth).mean()
            data.append(dict(bank=b,condition=c,method=m,budget=n,one_nn=expected,mlp=row.cpu_mlp,
                         ridge=ridge,prototype=proto,wrong=100*(~trusted).mean(),
                         exposed=100*(~trusted[votes]).mean(),match=100*(actual[votes]==truth).mean(),
                         repeated=100*inc.any(1).mean(),conflict=100*conflict.any(1).mean(),
                         collision=100*diff.mean(),coverage=100*coverage,clean_class_presence=100*(counts>0).mean(),
                         effective_classes=1/(mass@mass),same_cluster_near=100*(actual[:n]==actual[rep]).mean(),
                         mean_nn_cos=adj.max(1).mean()))
    pd.DataFrame(data).to_csv(HERE/f'head_check_{b}.csv',index=False,float_format='%.7f')
    print(b,len(data),flush=True)

def report():
    f=pd.concat([pd.read_csv(HERE/f'head_check_{b}.csv') for b in FIXED])
    assert len(f)==210
    f.to_csv(HERE/'head_check.csv',index=False,float_format='%.7f')
    for c in ['sym20','sym50','cifar100n']:
        t=f[f.condition.eq(c)].set_index(['bank','budget','method']).drop(columns='condition')
        parent=t.xs('fine_pc',level='method')
        tab=t.subtract(parent)
        print(c,'raw and changes')
        print(pd.concat([parent.mean().rename('parent'),tab.xs('disagreement',level='method').mean().rename('disagreement'),
                         tab.xs('smooth',level='method').mean().rename('smooth')],axis=1).T.round(2).to_string())
    s=f[f.condition.str.startswith('sym')].set_index(['bank','condition','budget','method'])
    d=s.subtract(s.xs('fine_pc',level='method')).drop('fine_pc',level='method')
    print('Correlation of paired differences with MLP')
    print(d.corr()['mlp'].round(2).to_dict())

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':report()
        else:run(b)
