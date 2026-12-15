"""Previously unused symmetric and asymmetric label draws, no tuning."""
import hashlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

import pilot
from pilot import HERE, ABL, order, unit, local, CASE, validated, metadata, membership, digest
from fresh_inputs import BANKS
SOURCE = Path('/private/tmp/cov-weight-head-20261215')
sys.path[:0] = [str(HERE.parents[2]),str(SOURCE)]
from vast_noisy.noise import generate_noise

SWITCH = '--switch' in sys.argv
MODE = '--mode' in sys.argv or SWITCH
REACH = '--reach' in sys.argv
RECHECK = next((a.split('=')[1] for a in sys.argv if a.startswith('--recheck=')),None)
LOCKED = '--closer' in sys.argv or MODE or REACH or RECHECK is not None
DRAWS = tuple(range(2026121511,2026121516)) if LOCKED else (2026121501,2026121502,2026121503)
TAG = 'locked' if LOCKED else 'unseen'
METHOD = 'pc_closer_every_vote' if LOCKED else 'pc_every_decay'
CASES = [k+str(r) for k in ('sym','asym') for r in (20,30,40,50)]


if MODE:
    # Post-hoc repeat on the SAME noise vectors. Never overwrite the locked panel.
    TAG = 'majority'
    METHOD = 'pc_closer_every_mode'
    CASES = ['asym40','asym50']
    if SWITCH:
        TAG = 'switch_repeats'
        METHOD = 'pc_switch_raw'
        CASES = ['asym20','asym30','asym40','asym50']


if REACH:
    assert not MODE
    TAG = 'reach_five'
    METHOD = 'pc_closer_reopen_votes'


if RECHECK:
    assert not (SWITCH or MODE or REACH)
    assert RECHECK in ('region_fallback','two','two_half')
    TAG = RECHECK + '_retest'
    METHOD = 'pc_closer_every_' + RECHECK
    CASES = ['asym40','asym50']


def digest_array(a):
    out=io.BytesIO()
    np.save(out,a,allow_pickle=False)
    return hashlib.sha256(out.getvalue()).hexdigest()


def annotated(bank,clean,case,seed):
    rate=int(case[-2:])/100.
    if bank=='imagenet50':
        # Original grid.prepare draws one permutation before the flip permutation.
        # The partition is always seed zero, only the simulated flips change.
        rng=np.random.default_rng(seed)
        rng.permutation(len(clean))
        ids=rng.permutation(len(clean))[:round(rate*len(clean))]
        other=(clean+rng.integers(1,50,len(clean)))%50
        y=clean.copy()
        y[ids]=other[ids] if case.startswith('sym') else (clean[ids]+1)%50
        return y
    groups=SOURCE/'superclasses.json'
    assert digest(groups)=='cd0b84973042743f1719cccfb94939d784659737e2aa74f46e86e8bcf25886ce'
    data=SimpleNamespace(train_labels=clean,classes=100,dataset='cifar100')
    return generate_noise(data,case[:-2],rate,seed,groups_path=str(groups))[0]


def run(bank):
    x,near,g,eligible,labels,test,truth=validated(bank)
    x=unit(x)
    test=unit(test)
    meta=metadata(bank)
    clean=np.load(local(Path(meta['annotations']['clean'][0])))
    for c in CASES:
        y=annotated(bank,clean,c,0)
        np.testing.assert_array_equal(y,np.load(local(Path(meta['annotations'][c][0]))))
        np.testing.assert_array_equal(y[eligible],labels[c])
    print('Verified all original noise vectors',bank,flush=True)
    if bank=='imagenet50':
        path=pilot.CACHE/'radius_screen_20261212/imagenet50/pc_r085/graph.npz'
        assert digest(path)==pilot.R85
        g=load_npz(path).astype(bool).tocsr()
    g.sort_indices()
    assert (g!=g.T).nnz==0 and g.diagonal().all()
    fixed={m:np.load(ABL/'long_grid/orders'/bank/f'{m}.npz')['ids'][:2000] for m in ('maxherding','probcover')}
    edges=None
    if LOCKED:
        import closer
        edges=closer.distances(bank,g,x)
        if bank=='byol':
            path=pilot.CACHE/'radius_screen_20261212/byol/pc_r060/graph.npz'
            assert digest(path)=='3849fad68e9cd96323dcf6a87aed76df0d17450bd1536b45fbceaea5433f3e00'
            graph=load_npz(path).astype(bool).tocsr()
            graph.sort_indices()
            fixed['control060']=pilot.pick(graph,np.zeros(len(x),bool),np.ones(len(x),np.int64),2000)
            old=np.load(pilot.BASE/'radius_screen_20261212/byol/orders/pc_r060.npz')
            np.testing.assert_array_equal(old['local'],fixed['control060'][:1400])
    cases=[(str(seed),c) for seed in DRAWS for c in CASES]
    if bank!='imagenet50':
        cases.insert(0,('fixed','cifar100n'))
    folder=HERE/TAG/bank
    folder.mkdir(exist_ok=True,parents=True)
    for draw,c in cases:
        path=folder/f'{draw}_{c}.csv'
        if path.exists():
            continue
        if draw=='fixed':
            y=labels[c]
            sha=meta['annotations'][c][1]
        else:
            full=annotated(bank,clean,c,int(draw))
            sha=digest_array(full)
            assert sha!=meta['annotations'][c][1]
            y=full[eligible]
        if SWITCH:
            import switch
            ids=switch.order(METHOD,x,x,near,g,edges,y,fixed['probcover'][:100])
        else:
            ids=order(METHOD,x,x,near,g,y,fixed['probcover'],edges)
        if draw=='fixed':
            np.testing.assert_array_equal(ids,np.load(HERE/bank/'orders'/c/f'{METHOD}.npz')['local'])
        data=[]
        for m,h in {**fixed,METHOD:ids}.items():
            sim=test @ x[h].T
            for b in range(100,2001,100):
                sel=h[:b]
                pred=y[sel[sim[:,:b].argmax(1)]]
                data.append(dict(bank=bank,draw=draw,condition=c,budget=b,method=m,seed=0,
                    annotation_sha256=sha,membership_key=membership(eligible[sel],y[sel]),
                    one_nn=100*np.mean(pred==truth)))
        np.savez_compressed(path.with_suffix('.npz'),selected=ids)
        pd.DataFrame(data).to_csv(path,index=False,float_format='%.6f')
        print(bank,c,draw,flush=True)


def collect():
    d=pd.concat([pd.read_csv(p,dtype={'draw':str}) for p in sorted((HERE/TAG).glob('*/*.csv'))])
    assert len(d)==(len(DRAWS)*3*len(CASES)+2)*20*3+int(LOCKED)*(len(DRAWS)*len(CASES)+1)*20
    assert d.groupby(['bank','condition','draw']).annotation_sha256.nunique().eq(1).all()
    assert d[d.bank!='imagenet50'].groupby(['draw','condition']).annotation_sha256.nunique().eq(1).all()
    synthetic=d[d.condition!='cifar100n']
    assert synthetic.groupby(['bank','condition']).annotation_sha256.nunique().eq(len(DRAWS)).all()
    assert set(synthetic.draw.astype(int))==set(DRAWS)
    t=synthetic.pivot(index=['bank','condition','budget','draw'],columns='method',values='one_nn')
    assert t[[METHOD,'maxherding','probcover']].notna().all().all()
    if MODE or REACH or RECHECK:
        old = pd.read_csv(HERE/'locked_scores.csv',dtype={'draw':str})
        keys = ['bank','draw','condition','method','budget']
        base = d[~d.method.eq(METHOD)].set_index(keys).sort_index()
        actual = old.set_index(keys).loc[base.index]
        pd.testing.assert_frame_equal(base,actual)
        target = old[old.method.eq('pc_closer_every_vote') & old.condition.isin(CASES)]
        ref = target.set_index(['bank','condition','budget','draw'])
        new = synthetic[synthetic.method.eq(METHOD)].set_index(['bank','condition','budget','draw'])
        pd.testing.assert_series_equal(new.annotation_sha256.sort_index(),ref.annotation_sha256.sort_index())
        t['pc_closer_every_vote'] = ref.one_nn
        assert t.pc_closer_every_vote.notna().all()
    t['best2']=t[['maxherding','probcover']].max(axis=1)
    rows=[]
    references=['probcover','maxherding','best2']
    if MODE or REACH or RECHECK:
        references+=['pc_closer_every_vote']
    if LOCKED:
        assert t.control060.notna().equals(pd.Series(t.index.get_level_values(0)=='byol',index=t.index))
        t['with060']=t[['best2','control060']].max(axis=1,skipna=False)
        references+=['control060','with060']
    for ref in references:
        avg=t[METHOD].sub(t[ref]).dropna().groupby(level=[0,1,2]).mean().round(6)
        for cap in [1400,2000]:
            part=avg.reset_index(name='gain').query('budget<=@cap')
            rows.append(part.assign(win=part.gain.gt(0),tie=part.gain.eq(0)).groupby(['bank','condition']).agg(
                wins=('win','sum'),ties=('tie','sum'),mean_pp=('gain','mean')).reset_index().assign(reference=ref,cap=cap))
    result=pd.concat(rows,ignore_index=True)
    result.to_csv(HERE/f'{TAG}.csv',index=False,float_format='%.6f')
    d.to_csv(HERE/f'{TAG}_scores.csv',index=False,float_format='%.6f')
    print(result.query('cap==1400 and reference=="probcover"').round(2).to_string(index=False))


if __name__=='__main__':
    args=[s for s in sys.argv[1:] if not s.startswith('--recheck=') and s not in ('--closer','--mode','--switch','--reach')]
    if args==['report']:
        collect()
    else:
        for bank in args or BANKS:
            run(bank)
