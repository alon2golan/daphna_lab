"""Freeze repeat-discount trajectories, then verify against the paired selector."""
import sys
import pandas as pd
import numpy as np
import pilot
from conflict_controls import order as control_order
from conflict_repeat import inputs,score,lock,comparisons,stats,sha
from radius_repeats import KEY, LEAD, BANKS, HERE, ORIGINAL, frozen, vectors, match

BKEY=['bank','condition','budget']
P='disagreement'
M='repeat_discount'


def more(b):
    x,near,g,e,y,_,_,base,edges=inputs(b)
    draws=list(vectors(b,e,y,frozen('locked_scores').query("bank==@b")))
    orders={}
    for d,c,digest,v in draws:
        if d=='fixed':
            ids=np.load(HERE/f'conflict_repeat_{b}.npz')[c]
            np.testing.assert_array_equal(v,y[c])
        else:
            ids=pilot.order('pc_closer_repeat',x,x,near,g,v,base,edges,score=score)
        np.testing.assert_array_equal(ids[:100],base[:100])
        assert len(ids)==len(np.unique(ids))==2000
        orders[d+'_'+c]=ids
        print(b,d,c,'complete',flush=True)
    path=HERE/f'conflict_grid_{b}.npz'
    if path.exists():
        with np.load(path) as stored:
            for c,v in orders.items():np.testing.assert_array_equal(v,stored[c])
    else:np.savez_compressed(path,**orders)


def pin():
    rows=[]
    for b in BANKS:
        path=HERE/f'conflict_grid_{b}.npz'
        base=np.load(HERE/f'scale_{b}.npz')[f'plain_{ORIGINAL[b]}']
        with np.load(path) as orders:
            for key,ids in orders.items():
                d,c=key.split('_')
                np.testing.assert_array_equal(ids[:100],base[:100])
                assert len(np.unique(ids))==len(ids)==2000
                rows.append(dict(bank=b,draw=d,condition=c,candidate=sha(ids)))
    assert len(rows)==122
    path=HERE/'conflict_grid_lock.csv'
    text=pd.DataFrame(rows).to_csv(index=False).encode()
    if path.exists():assert path.read_bytes()==text
    else:path.write_bytes(text)
    print('Locked',pilot.digest(path))


def evaluate(extra):
    if extra:pin()
    else:lock()
    rows=[]
    for b in BANKS:
        x,_,_,e,y,test,truth,base,_=inputs(b)
        if extra:
            draws=vectors(b,e,y,frozen('locked_scores').query("bank==@b"))
            saved=np.load(HERE/f'conflict_grid_{b}.npz')
        else:
            meta=pilot.metadata(b)['annotations']
            draws=[('fixed' if c=='cifar100n' else '0',c,meta[c][1],v) for c,v in y.items()]
            saved=np.load(HERE/f'conflict_repeat_{b}.npz')
        for d,c,digest,v in draws:
            new=saved[d+'_'+c if extra else c]
            if extra:ref=control_order(b,c,d)
            else:ref=control_order(b,c)
            np.testing.assert_array_equal(new[:100],ref[:100])
            np.testing.assert_array_equal(base[:100],ref[:100])
            for method,a in [(M,new),(P,ref)]:
                sim=test@x[a].T
                for n in range(100,2001,100):
                    sel=a[:n]
                    nn=sel[sim[:,:n].argmax(axis=1)]
                    rows.append(dict(bank=b,draw=d,condition=c,budget=n,method=method,seed=0,
                        annotation_sha256=digest,membership_key=pilot.membership(e[sel],v[sel]),
                        changed=len(np.setdiff1d(sel,ref[:n])),one_nn=100*np.mean(v[nn]==truth)))
    frame=pd.DataFrame(rows)
    raw=frozen('locked_scores' if extra else 'accuracy')
    raw=raw[raw.method.eq(LEAD)]
    keys=(KEY if extra else BKEY)+['annotation_sha256','membership_key','seed']
    replay=frame[frame.method.eq(P)].merge(raw,on=keys,validate='one_to_one')
    assert len(frame)==len(replay)*2==(4880 if extra else 1160)
    np.testing.assert_allclose(replay.one_nn_x,replay.one_nn_y,rtol=0,atol=1.e-6)
    tag='conflict_grid' if extra else 'conflict_repeat'
    frame.to_csv(HERE/f'{tag}_trials.csv',index=False,float_format='%.7f')
    q=frame.pivot(index=KEY if extra else BKEY,columns='method',values='one_nn').reset_index()
    if extra:
        data=match()
        q=q.merge(data,on=KEY,validate='one_to_one')
        np.testing.assert_allclose(q[P],q[LEAD],atol=1.e-6)
        assert len(q)==1708
        q=q.groupby(BKEY).mean(numeric_only=True).reset_index()
        refs=['probcover','maxherding','tuned','adversarial',P]
    else:
        refs=['originals','with_npc','fine_pc','maxherding','uherding','published','npc','budget_oracle',P]
        q=q.merge(comparisons()[BKEY+refs[:-1]],on=BKEY,validate='one_to_one')
        assert len(q)==580
    report=pd.DataFrame(stats(q,'1NN',[M,P],refs,[1400] if extra else [1400,2000]))
    report.to_csv(HERE/f'{tag}_summary.csv',index=False,float_format='%.7f')
    s=report[report.limit.eq(1400)&report.method.eq(M)&report.reference.eq(P)].copy()
    s['case']=s.condition.str.replace('^asym[45]0$','high',regex=True).str.replace('[0-9]+$','',regex=True)
    print(s.groupby(['case','bank']).mean_pp.mean().unstack().round(3).to_string())


if __name__=='__main__':
    task=sys.argv[1]
    if task=='base':evaluate(False)
    elif task=='extra':evaluate(True)
    elif task=='lock':pin()
    else:more(task)
