"""Retrospective reporting bands. Reuse the locked experiment set and saved validation predictions."""
from report import score,result,ROOT,UI,L,G,BANKS,np,pd,ALL
import sys
sys.path.insert(0,str(UI.parent))
from vast_herding_dashboard_20261120.budget_bands import BANDS,bands,leaders,BUDGETS
assert ALL==BUDGETS
TIERS=['low','mid','high']

def compute(p):
    summaries=[]
    segments=[]
    scaled=[]
    active=[]
    for case in ['clean','sym','human','sym20','sym30','sym40','sym50']:
        test=score(p,0,case)
        valid=score(p,0,case,0)
        bound=np.maximum(test[L],test[G])
        repeats=[score(p,i,case) for i in (1,2)] if 'repeats' in p else []
        for scheme,cuts in zip(['paper','early'],BANDS.values()):
            ix=list(bands(cuts).values())
            w=leaders(valid,test,cuts,bound)
            for tier,r,s in zip(TIERS,w,ix):
                k=r['choice']
                v=test[k][...,s]
                a=dict(scheme=scheme,case=case,tier=tier)
                extra={}
                if repeats and all(k in d for d in repeats):
                    stats=result(np.stack([d[k][...,s] for d in repeats]),
                                 np.stack([np.maximum(d[L],d[G])[...,s] for d in repeats]))
                    extra={'repeat_'+k1:v1 for k1,v1 in stats.items()}
                summaries.append(dict(**a,**r,settings=len(test),
                    gain_vs_low=v.mean()-test[w[0]['choice']][...,s].mean(),
                    gain_vs_local=v.mean()-test[L][...,s].mean(),
                    gain_vs_global=v.mean()-test[G][...,s].mean(),
                    **extra))
                for axis,items in [(0,BANKS),(1,['random','maxherding','probcover'])]:
                    for j,name in enumerate(items[:v.shape[axis]]):
                        ref=bound[...,s].take(j,axis)
                        own=max(valid,key=lambda m:valid[m][...,s].take(j,axis).mean())
                        segments.append(dict(**a,group=name,choice=k,group_pick=own,
                            local_choice_gain=test[own][...,s].take(j,axis).mean()-ref.mean(),
                            **result(v.take(j,axis),ref)))
        va,te=[{key:x[:,1:] for key,x in d.items()} for d in (valid,test)]
        for tier,row in zip(TIERS,leaders(va,te,(2000,6000),bound[:,1:])):
            active.append(dict(case=case,tier=tier,**row))
        # Use total labels per possible class, weighting banks equally despite different checkpoint counts.
        for i,tier in enumerate(TIERS):
            masks=[list(bands((20*c,60*c)).values())[i] for c in [100,100,50][:bound.shape[0]]]
            def macro(x):return np.mean([x[b,...,s].mean() for b,s in enumerate(masks)])
            chosen=max(valid,key=lambda k:macro(valid[k]))
            peak=max(test,key=lambda k:macro(test[k]))
            scaled.append(dict(case=case,tier=tier,choice=chosen,accuracy=macro(test[chosen]),
                               gain=macro(test[chosen]-bound),peak=peak,maximum=macro(test[peak])))
    return pd.DataFrame(summaries),pd.DataFrame(segments),pd.DataFrame(scaled),pd.DataFrame(active)

if __name__=='__main__':
    p=dict(np.load(UI/'neighbour_extended.npz',allow_pickle=False))
    df,sub,scaled,active=compute(p)
    for name,f in [('budget_winners',df),('budget_transfer',sub),('per_class',scaled),('active_only',active)]:
        f.to_csv(ROOT/(name+'.csv'),index=False,float_format='%.6f')
    print(df.iloc[:18][['case','band','choice','accuracy','gain','wins','pairs','peak','maximum','within_01','gain_vs_fixed','gain_vs_low']].round(3).to_string(index=False))
    print(scaled.iloc[:6].round(3).to_string(index=False))
