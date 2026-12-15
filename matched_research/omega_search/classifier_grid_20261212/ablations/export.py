"""Pack per-prefix counts for the dashboard, plus reproducible aggregate results."""
from data import *

def export():
    payload={}
    runs=[]
    details=[]
    index={}
    for b in BANKS:
        cells,raw,den,logs=load(b)
        assert len(logs)==36 and len(raw)==310,(b,len(raw),len(logs))
        for d in [0,1,2]:
            if d:
                with np.load(HERE/f'results/{b}/repeat{d}.npz') as f:
                    raw={k:f[k] for k in f.files if k!='info'}
                    logs.append((f'repeat{d}',json.loads(str(f['info']))))
            keys=sorted(raw)
            assert index.setdefault(bool(d),keys)==keys
            payload[f'{b}{d}']=np.stack([raw[k] for k in keys])
            payload[b+'_den']=den
            assert (payload[f'{b}{d}']<=den).all() and (payload[f'{b}{d}']>=0).all()
            cases=json.loads((HERE/f'{b}.json').read_text())['cases']
            for k,v in raw.items():
                a=balanced(v)*100./den
                for split,s in [('clean',slice(1)),('symmetric',slice(1,5)),('human',slice(5,6))]:
                    if b=='imagenet50' and split=='human':continue
                    for end in (14,20):
                        acc=a[:,s,:end]
                        dif=acc[...,1]-balanced(raw[REF])[:,s,:end,1]*100./den[1]
                        details.append(dict(bank=b,draw=d,name=k,regime=split,end=end*100,
                                            val=acc[...,0].mean(),test=acc[...,1].mean(),gain=dif.mean(),
                                            wins=(dif>1e-6).sum(),ties=(abs(dif)<1e-6).sum(),pairs=dif.size))
        for part,info in logs:
            runs.append(dict(bank=b,job=part,device=info['device'],seconds=info['seconds']))
    payload['keys']=np.array(index[False])
    payload['repeats']=np.array(index[True])
    np.savez_compressed(UI/'neighbour_ablations.npz',**payload)
    pd.DataFrame(runs).to_csv(HERE/'runtime.csv',index=False,float_format='%.4f')
    df=pd.DataFrame(details)
    df.to_csv(HERE/'summary.csv',index=False,float_format='%.6f')
    for regime in ['clean','symmetric','human']:
        for d in [0,1]:
            f=df[(df.end==1400)&(df.regime==regime)&((df.draw>0) if d else (df.draw==0))]
            print(regime,'repeat' if d else 'main')
            print(f.groupby('name').agg({'val':'mean','test':'mean','gain':'mean','wins':'sum','pairs':'sum'}).nlargest(6,'test').round(3))
    print(len(index[False]),len(index[True]),len(runs))

if __name__=='__main__':export()
