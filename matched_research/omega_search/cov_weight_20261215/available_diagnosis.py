"""Post-selection only. Account for every change in 1NN accuracy without using truth to select."""
import numpy as np
import pandas as pd
from available_neural import selection, HERE, KEY, BANKS, inputs, pilot, ARMS
from noise_transfer import FIXED


def diagnose(b):
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    t=pd.read_csv(HERE/'available_mlp.csv')
    rows=[]
    for (c,m),g in t[t.bank.eq(b)&t.method.isin([*ARMS,'fine_pc'])].groupby(['condition','method']):
        ids=selection(b,c,m,e,y[c])[:1400]
        observed=y[c][ids]
        true=y['clean'][ids]
        sim=test@x[ids].T
        gram=x[ids]@x[ids].T
        r=FIXED[b]/1000
        within=gram>1-r*r/2
        np.fill_diagonal(within,False)
        conflict=within&(observed[None,:]!=observed[:,None])
        for row in g.itertuples():
            n=row.budget
            assert row.membership_key==pilot.membership(e[ids[:n]],observed[:n])
            assert row.annotation_sha256==ann[c][1]
            index=sim[:,:n].argmax(axis=1)
            good=true[index]==truth
            correct=observed[index]==truth
            error=observed[index]!=true[index]
            assert abs(row.one_nn-100*correct.mean())<1.e-6
            assert correct.sum()==good.sum()-(good&error).sum()+(~good&correct).sum()
            rows.append(dict(bank=b,condition=c,budget=n,method=m,one_nn=row.one_nn,mlp=row.cpu_mlp,
               conflict=100*conflict[:n,:n].any(1).mean(),repeated=100*within[:n,:n].any(1).mean(),
               wrong=100*(observed[:n]!=true[:n]).mean(),exposed=100*error.mean(),match=100*good.mean(),
               harm=100*(good&error).mean(),rescue=100*(~good&correct).mean(),
               coverage=100*(sim[:,:n].max(1)>1-r*r/2).mean()))
    return rows


if __name__=='__main__':
    t=pd.DataFrame([r for b in BANKS for r in diagnose(b)])
    assert len(t)==120 and t.groupby(KEY).size().eq(5).all()
    verified=t[t.method.isin(['fine_pc','disagreement'])].merge(
        pd.read_csv(HERE/'head_check.csv'),on=KEY+['method'],validate='one_to_one')
    assert len(verified)==48
    for k in ['one_nn','mlp','conflict','repeated','wrong','exposed','match','coverage']:
        np.testing.assert_allclose(verified[k+'_x'],verified[k+'_y'],atol=1.e-6)
    t.to_csv(HERE/'available_diagnosis.csv',index=False,float_format='%.7f')
    a=t.set_index([*KEY,'method'])
    d=a.xs('mix_available',level='method')-a.xs('mix_disagreement',level='method')
    print(d.groupby('condition').mean().round(3).to_string())
    part=d[d.index.get_level_values('condition')!='cifar100n']
    print(part.mean().round(3).to_dict())
    print((part>0).sum().to_dict())
    print(t[t.condition.str.startswith('sym')].groupby('method').mean(numeric_only=True).round(3).to_string())
