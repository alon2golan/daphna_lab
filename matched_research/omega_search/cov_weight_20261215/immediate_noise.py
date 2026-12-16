"""Analytic noisy 1NN for label-independent orders, checked by paired Monte Carlo."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from direction_interval import original,ref_frame,inputs,FIXED,RADII,HERE,pilot
from noise_report import KEY

SEED=2026121632
REPS=200
METHODS=['maxherding','probcover','plain','fine_pc','now1','now3','unit1','unit3','mix']
CONTROLS=METHODS[:4]
BUDGETS=range(100,2001,100)
def transitions(b,clean):
    if b=='imagenet50':return (clean+1)%50
    path=Path('/private/tmp/cov-weight-head-20261215/superclasses.json')
    assert pilot.digest(path)=='cd0b84973042743f1719cccfb94939d784659737e2aa74f46e86e8bcf25886ce'
    next_class=np.full(100,-1)
    for group in json.loads(path.read_text()).values():
        next_class[group]=np.roll(group,-1)
    assert (next_class>=0).all() and (next_class!=np.arange(100)).all()
    return next_class[clean]

def full_draws(b,clean,successor,c,reps=REPS):
    n=len(clean)
    classes=50 if b=='imagenet50' else 100
    rate=int(c[-2:])/100
    fixed=classes==50 or c.startswith('sym')
    flips=round(n*rate) if classes==50 else int(n*rate)
    out=np.empty((reps,n),np.uint8)
    for i in range(reps):
        rng=np.random.default_rng([SEED,i,classes])
        chosen=rng.permutation(n)[:flips] if fixed else np.flatnonzero(rng.random(n)<rate)
        out[i]=clean
        if c.startswith('sym'):
            out[i,chosen]=(clean[chosen]+rng.integers(1,classes,len(chosen)))%classes
        else:out[i,chosen]=successor[chosen]
    if fixed:assert (np.count_nonzero(out!=clean,axis=1)==flips).all()
    return out,flips/n if fixed else rate

def matrix(owner,truth,classes,budget):
    # Each entry counts test images with class k whose nearest selected image is i.
    return np.bincount(owner*classes+truth,minlength=budget*classes).reshape(budget,classes)

def score(h,observed):
    return h[np.arange(len(h)),observed].sum(axis=-1)*(100/h.sum())

def run(b):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    classes=50 if b=='imagenet50' else 100
    clean=np.load(pilot.local(ann['clean'][0])).astype(int)
    np.testing.assert_array_equal(clean[eligible],y['clean'])
    successor=transitions(b,clean)
    assert (successor!=clean).all()
    original_scores=ref_frame(b)
    scale=pd.read_csv(HERE/f'scale_scores_{b}.csv')
    frozen=np.load(HERE/f'scale_{b}.npz')
    imm=pd.read_csv(HERE/f'immediate_scores_{b}.csv')
    new=np.load(HERE/f'immediate_orders_{b}.npz')
    seq={}; hist={};rows=[];observed={}
    for m in METHODS:
        if m in ['maxherding','probcover']:
            ids=original(b,'clean',m,eligible)[:2000]
            if b=='imagenet50' and m=='probcover' and len(ids)<2000:
                from grid_validation import build,graph
                g=graph(build(x,[650]),1)
                early=ids
                ids=pilot.pick(g,np.zeros(len(x),bool),np.ones(len(x),np.int64),2000)
                np.testing.assert_array_equal(ids[:len(early)],early)
            recorded=original_scores[original_scores.method.eq(m)]
        elif m in ['fine_pc','plain']:
            r=(FIXED if m=='fine_pc' else RADII)[b]
            ids=frozen[f'plain_{r}']
            recorded=scale[scale.method.eq('plain')&scale.radius.eq(r)]
        else:
            g='now1' if m.endswith('1') else 'now3'
            how='directed' if m.startswith('unit') else ('binary' if m=='mix' else 'scalar')
            ids=new[g+'_'+how]
            recorded=imm[imm.geometry.eq(g)&imm.method.eq(how)]
        seq[m]=eligible[ids]
        assert len(np.unique(ids))==2000
        ref=recorded.set_index(['condition','budget'])
        path=test@x[ids].T
        for n in BUDGETS:
            h=matrix(path[:,:n].argmax(1),truth.astype(int),classes,n)
            hist[m,n]=h.astype(np.int32)
            for c,v in y.items():
                row=ref.loc[c,n]
                assert row.annotation_sha256==ann[c][1] and row.membership_key==pilot.membership(seq[m][:n],v[ids[:n]])
                obs=score(h,v[ids[:n]])
                assert abs(row.one_nn-obs)<1e-5
                observed[m,c,n]=obs
    simulations={}
    checks=[]
    for c in y:
        fresh=c.startswith(('sym','asym'))
        if fresh:
            draws,rho=full_draws(b,clean,successor,c)
            import hashlib
            checks.append(dict(bank=b,condition=c,draws=REPS,seed=SEED,sha256=hashlib.sha256(draws.tobytes()).hexdigest()))
            changed=y[c]!=y['clean']
            if c.startswith('asym'):np.testing.assert_array_equal(y[c][changed],successor[eligible[changed]])
        values=[]
        for m in METHODS:
            ids=seq[m]
            if fresh:labels=draws[:,ids].copy()
            curves=[]
            for n in BUDGETS:
                a=observed[m,'clean',n]
                if fresh:
                    h=hist[m,n]
                    flip=(100-a)/(classes-1) if c.startswith('sym') else score(h,successor[ids[:n]])
                    exact=(1-rho)*a+rho*flip
                    sims=score(h,labels[:,:n])
                else:
                    exact=observed[m,c,n]
                    sims=np.asarray([exact])
                curves.append(sims)
                rows.append(dict(bank=b,condition=c,method=m,budget=n,observed=observed[m,c,n],
                                 expected=exact,simulated=sims.mean(),replicates=len(sims)))
            values.append(curves)
        simulations[c]=np.array(values)
        print(b,c,'checked',flush=True)
    pd.DataFrame(checks).to_csv(HERE/f'noise_hash_{b}.csv',index=False)
    pd.DataFrame(rows).to_csv(HERE/f'fixed_noise_{b}.csv',index=False,float_format='%.9f')
    np.savez_compressed(HERE/f'fixed_noise_{b}.npz',**simulations)

def report():
    ids=pd.concat([pd.read_csv(HERE/f'noise_hash_{b}.csv') for b in FIXED])
    assert len(ids)==40 and ids.query('bank!="imagenet50"').groupby('condition').sha256.nunique().eq(1).all()
    audit=pd.concat([pd.read_csv(HERE/f'fixed_noise_{b}.csv') for b in FIXED],ignore_index=True)
    assert len(audit)==980*len(METHODS) and not audit.duplicated(KEY+['method']).any()
    audit.to_csv(HERE/'fixed_noise_raw.csv',index=False,float_format='%.9f')
    out=[]
    for b in FIXED:
        raw=pd.read_csv(HERE/f'fixed_noise_{b}.csv')
        sims=np.load(HERE/f'fixed_noise_{b}.npz')
        for c,d in raw.groupby('condition'):
            obs=sims[c]
            assert obs.shape==(9,20,int(d.replicates.iloc[0]))
            expected=d.pivot(index='method',columns='budget',values='expected').loc[METHODS].values
            np.testing.assert_allclose(obs.mean(2),d.pivot(index='method',columns='budget',values='simulated').loc[METHODS].values,atol=1e-7)
            for m in ('now3','now1'):
                r=METHODS.index(m)
                ref=np.argmax(expected[:4],axis=0)
                fixed=obs[ref,np.arange(20)]
                delta=obs[r]-fixed
                for i,n in enumerate(BUDGETS):
                    out.append(dict(bank=b,condition=c,geometry=m,budget=n,reps=obs.shape[2],
                        expected=expected[r,i],control=expected[ref[i],i],leader=METHODS[ref[i]],
                        gain=expected[r,i]-expected[ref[i],i],mean_draw=delta[i].mean(),
                        win_fixed=np.mean(delta[i].round(6)>0),win_all=np.mean((obs[r,i]-obs[:4,i].max(axis=0)).round(6)>0),
                        draw_gain=(obs[r,i]-obs[:4,i].max(axis=0)).mean()))
    result=pd.DataFrame(out)
    assert len(result)==1960 and not result.duplicated(KEY+['geometry']).any()
    result.to_csv(HERE/'fixed_noise.csv',index=False,float_format='%.8f')
    v=result.query('budget<=1400 and geometry=="now3" and reps>1').copy()
    v['regime']=v.condition.str[:-2]
    print(v.groupby(['bank','regime'])[['gain','mean_draw','win_fixed','win_all','draw_gain']].mean().round(3))

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':report()
        else:run(b)
