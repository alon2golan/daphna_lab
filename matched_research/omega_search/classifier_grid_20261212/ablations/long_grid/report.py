"""All paired gains use the same label IDs. Average random shuffles inside each selector."""
from assemble import *
def score(data,d,case,split=1):
    pieces=[]
    for b in BANKS:
        if case=='human' and b=='imagenet50':continue
        rates={'clean':slice(1),'sym':slice(1,5),'human':slice(5,6),
               **{'sym'+str(r):slice(i,i+1) for i,r in enumerate([20,30,40,50],1)}}
        a=data[b+str(d)][:,:,rates[case],:,split].astype(float)*100/data[b+'_den'][split]
        pieces.append(np.stack((a[:,:10].mean(1),a[:,10],a[:,11]),1))
    return dict(zip(data['repeats' if d else 'keys'],np.stack(pieces,1)))

def result(values,ref):
    gain=(values-ref).round(8)
    return dict(accuracy=values.mean(),gain=gain.mean(),wins=(gain>0).sum(),ties=(gain==0).sum(),pairs=gain.size)
def write_report():
    data=dict(np.load(UI/'neighbour_extended.npz',allow_pickle=False))
    blend=data['winner'].item()
    windows={'100-1400':slice(14),'1500-2000':slice(14,20),'2500-10000':slice(20,None),'10000':slice(-1,None)}
    records=[]
    specific=[]
    children=[]
    transfer=[]
    winners=read(ROOT/'winners.json')['parent']
    draws=[0,1,2] if 'repeats' in data else [0]
    for d in draws:
        for case in ['clean','sym','human','sym20','sym30','sym40','sym50']:
            test=score(data,d,case)
            valid=score(data,d,case,0)
            for period,ix in windows.items():
                short={S,blend,'reg0.75_a1','reg0.5_a0.75',G,L,'k0_a0.4','k0_a0.3','joint100_l0.5_a0.75','fusion0.4_b0'}
                for key,arr in test.items():
                    if key in short:
                        specific.append(dict(draw=d,regime=case,period=period,key=key,reference='original_upper_bound',
                                             **result(arr[...,ix],np.maximum(test[L],test[G])[...,ix])))
                        for ref in sorted(short & test.keys()):
                            specific.append(dict(draw=d,regime=case,period=period,key=key,reference=ref,**result(arr[...,ix],test[ref][...,ix])))
                    if case not in ['clean','sym','human']:continue
                    records.append(dict(draw=d,regime=case,period=period,key=key,validation=valid[key][...,ix].mean(),
                                        **result(arr[...,ix],test[L][...,ix])))
                    if key in short:
                        for axis,names in [(0,BANKS),(1,['random','maxherding','probcover'])]:
                            for i,name in enumerate(names[:arr.shape[axis]]):
                                transfer.append(dict(draw=d,regime=case,period=period,key=key,slice=name,
                                    **result(arr[...,ix].take(i,axis),test[L][...,ix].take(i,axis))))
                for parent,key in winners.items():
                    if key in test and parent in test:
                        children.append(dict(draw=d,regime=case,period=period,key=key,parent=parent,
                                        **result(test[key][...,ix],test[parent][...,ix])))
    for table,rows in [('rankings',records),('comparisons',specific),('per_parent',children),('transfer',transfer)]:
        f=pd.DataFrame(rows)
        f.to_csv(ROOT/(table+'.csv'),index=False,float_format='%.6f')
    df=pd.DataFrame(records)
    print(df.query('draw==0').groupby(['period','regime']).apply(lambda f:f.nlargest(1,'accuracy'),include_groups=False)[['key','accuracy','gain']].round(3).to_string())
if __name__=='__main__':write_report()
