from lock_followup import *
def combined(draw=0):
    ui=ROOT.parents[4]/'vast_herding_dashboard_20261120'
    archive=dict(np.load(ui/'neighbour_ablations.npz'))
    group=[]
    for b in BANKS:
        if not draw:
            s,meta=long_children(b)
            for p in (ROOT/'results'/b).glob('sweep*.npz'):
                with np.load(p) as y:
                    for key in y.files:
                        if key=='info':continue
                        s[key]=np.concatenate([archive[b+'0'][archive['keys'].tolist().index(key)],y[key]],axis=2)
        else:
            with np.load(ROOT/'results'/b/f'extra{draw}.npz') as y:s={k:y[k] for k in y.files if k!='info'}
        group.append(s)
    return group,archive
def stack(group,archive):
    d={}
    for k in sorted(set.intersection(*[set(s) for s in group])):
        for i,b in enumerate(BANKS):
            v=group[i][k][...,1].astype(float)*100/archive[b+'_den'][1]
            x=np.stack([v[:10].mean(0),v[10],v[11]])
            for r,l in [('clean',slice(1)),('sym',slice(1,5)),('human',slice(5,6))]:
                if r=='human' and i==2:continue
                d.setdefault(r,{}).setdefault(k,[]).append(x[:,l,:])
    return {r:{k:np.stack(v) for k,v in dd.items()} for r,dd in d.items()}
def show(d,ref='k13_a0.25'):
    for r,g in d.items():
        for h,s in [('low',slice(14)),('long',slice(20,None))]:
            print(r,h)
            best=max(g,key=lambda k:g[k][...,s].mean())
            print('winner',best)
            for k in dict.fromkeys([ref,'reg0.75_a1','reg0.5_a0.75','reg0.75_a1.25','joint100_l0.5_a0.75','joint5_l0.5_a1','joint5_l0.5_a0.75',best]):
                val=g[k][...,s]
                delta=(val-g[ref][...,s]).round(8)
                print(k,round(float(val.mean()),3),round(float(delta.mean()),3),(delta>0).sum(),delta.size,delta.mean((1,2,3)).round(3))
if __name__=='__main__':
    show(stack(*combined()))
