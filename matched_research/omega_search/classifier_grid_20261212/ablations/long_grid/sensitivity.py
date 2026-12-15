"""Does separate tuning transfer? All selections here use archived validation accuracies."""
from regimes import *
def tables(p):
    holdout=[]
    repeats=[]
    checks=[]
    for case in ['clean','sym','human','sym20','sym30','sym40','sym50']:
        val,test=[score(p,0,case,j) for j in (0,1)]
        extra=[score(p,d,case) for d in (1,2)]
        for scope,ix in [('All',slice(None)),('AL',slice(1,None))]:
            va,te=[{k:x[:,ix] for k,x in d.items()} for d in (val,test)]
            bound=np.maximum(te[L],te[G])
            ranges=list(bands((2000,6000)).values())
            selected=leaders(va,te,(2000,6000),bound)
            for tier,row,s in zip(TIERS,selected,ranges):
                k=row['choice']
                if all(k in d and row['fixed'] in d for d in extra):
                    scores=np.stack([d[k][:,ix,...,s] for d in extra])
                    common=np.stack([d[row['fixed']][:,ix,...,s] for d in extra])
                    ref=np.stack([np.maximum(d[L],d[G])[:,ix,...,s] for d in extra])
                    repeats.append(dict(scope=scope,case=case,tier=tier,choice=k,
                                        gain_vs_fixed=(scores-common).mean(),**result(scores,ref)))
                for base in [L,G,SINGLE,SHARED,'k0_a0.4','fusion0.4_b30','fusion0.4_b15','fusion0.4_b60',row['fixed']]:
                    checks.append(dict(scope=scope,case=case,tier=tier,choice=k,baseline=base,
                                       **result(te[k][...,s],te[base][...,s])))
            if case=='human':continue
            for name,train,hold in [('CIFAR-100',[2],[0,1]),('ImageNet50',[0,1],[2])]:
                filtered={k:x[train] for k,x in va.items()}
                evals={k:x[hold] for k,x in te.items()}
                for tier,r in zip(TIERS,leaders(filtered,evals,(2000,6000),bound[hold])):
                    holdout.append(dict(scope=scope,case=case,tier=tier,held_out=name,**r))
    return [pd.DataFrame(t).drop_duplicates() for t in (holdout,repeats,checks)]

SINGLE='joint100_l0.5_a0.75'
SHARED='reg0.75_a1.25'
if __name__=='__main__':
    p=dict(np.load(UI/'neighbour_extended.npz'))
    df,repeats,checks=tables(p)
    for name,f in [('budget_holdout',df),('budget_repeats',repeats),('against_fixed',checks)]:
        f.to_csv(ROOT/(name+'.csv'),index=False,float_format='%.6f')
    print(df[df.case.isin(['clean','sym'])].groupby(['scope','case','held_out'])[['gain','gain_vs_fixed']].mean().round(3))
    print(repeats[repeats.case.isin(['clean','sym','human']) & repeats.scope.eq('AL')][['case','tier','choice','gain','gain_vs_fixed','wins','pairs']].round(3))
