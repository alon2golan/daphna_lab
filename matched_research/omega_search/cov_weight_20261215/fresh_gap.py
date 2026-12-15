"""New annotation draws, primaries locked in FRESH_GAP.md."""
import sys
import numpy as np
import pandas as pd
from relative_gain import BANKS,order
from noise_transfer import inputs, geometry, pilot, score, FIXED, target, HERE
from unseen import annotated,digest_array
from spread import RADII

DRAWS=(2026121601,2026121602,2026121603)
CASES=('sym20','sym30','sym40','sym50')
METHODS=('mh_disagreement','relative_votes','disagreement','smooth')
ALL=(*METHODS,'maxherding','fine_pc','plain','probcover')

def smooth(name,x,near,g,covered,current,ids,observed):
    v=target('pc_disagreement',x,near,g,covered,current,ids,observed)
    return v+v[near].sum(1)

def run(b):
    x,test,truth,eligible,labels,frozen,_,near,_,annotations=inputs(b)
    g,edges,fine=geometry(b,x,frozen)
    mh=np.load(pilot.ABL/f'long_grid/orders/{b}/maxherding.npz')['ids'][:2000]
    old=np.load(HERE/f'scale_{b}.npz')[f'plain_{round(1000*RADII[b])}']
    pc=np.load(pilot.ABL/f'long_grid/orders/{b}/probcover.npz')['ids'][:2000]
    clean=np.load(pilot.local(annotations['clean'][0]))
    for c in CASES:
        np.testing.assert_array_equal(annotated(b,clean,c,0)[eligible],labels[c])
    rows=[]
    saved={}
    plans=[(d,c) for d in DRAWS for c in CASES]
    if b!='imagenet50':
        plans.insert(0,(0,'cifar100n'))
    for d,c in plans:
        if d:
            full=annotated(b,clean,c,d)
            sha=digest_array(full)
            v=full[eligible]
        else:
            v=labels[c]
            sha=annotations[c][1]
        paths={'maxherding':mh,'fine_pc':fine,'plain':old,'probcover':pc}
        for m in METHODS:
            if m in ('mh_disagreement','relative_votes'):
                ids=order(b,x,near,v,m,mh)
            else:
                rule=smooth if m=='smooth' else target
                ids=pilot.order('pc_closer_disagreement',x,x,near,g,v,fine,edges,score=rule)
            paths[m]=ids
            saved[f'{d}_{c}_{m}']=ids
            if not d:
                prefix={'disagreement':'noise_fixed','smooth':'noise_radius'}.get(m,'relative_gain')
                np.testing.assert_array_equal(np.load(HERE/f'{prefix}_{b}.npz')[c+'_'+m],ids)
        for m,ids in paths.items():
            parent=mh if m in ('relative_votes','mh_disagreement') else fine if m in ('disagreement','smooth') else ids
            for z in score(b,c,m,0,ids,parent,eligible,v,{c:(None,sha)},x,test,truth):
                del z['radius']
                rows.append(dict(z,draw=d))
        print(b,d,c,len(rows),flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(HERE/f'gap_draws_{b}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'gap_draws_{b}.npz',**saved)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
