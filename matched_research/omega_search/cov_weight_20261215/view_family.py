"""Joint paired bootstrap for the seven two-view selectors on the primary banks."""
import numpy as np
import pandas as pd

from chance_intervals import (published, original, ref_frame, correct, HERE, inputs, cases,
                              BANKS, comparisons)
from view_average import history as timing
from view_volume import history as volume
from view_metric import history as metric

PATHS = {'instantf':timing,'joint_cos':timing,'separate':timing,
         'local_cov':metric,'global_cov':metric,'graph_scale':volume,'both_scale':volume}
DRAWS = 2000


def resample(candidates, controls, truth, seed):
    # Average candidates over budgets before resampling. Reference maxima must be taken per budget.
    k = len(candidates)
    n = len(truth)
    levels = np.unique(truth)
    groups = np.array([np.flatnonzero(truth==label) for label in levels])
    count = groups.shape[1]
    assert len(levels)*count == n
    source = np.vstack([candidates.mean(axis=1), controls.reshape(-1,n)]).astype('f')
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(DRAWS//100):
        w = np.empty((100,n),dtype='f')
        w[:,groups] = rng.multinomial(count, np.ones(count)/count, size=(100,len(levels)))
        hits = (w@source.T).astype(float)
        ref = hits[:,k:].reshape(100,len(controls),14).max(axis=1).mean(axis=1)
        result.append(100*(hits[:,:k]-ref[:,None])/n)
    return np.vstack(result)


def band(estimated, bootstrap):
    se = bootstrap.std(axis=0, ddof=1)
    assert np.isfinite(se).all() and se.min()>0
    maxima = np.max(np.abs(bootstrap-estimated)/se, axis=1)
    radius = np.quantile(maxima,.95,method='higher')
    return estimated-radius*se, estimated+radius*se, radius


def evaluate(include_split=False):
    paths=dict(PATHS)
    base = comparisons()
    tables = {f:pd.read_csv(HERE/f'{f}_trials.csv') for f in ['view_average','view_metric','view_volume']}
    trial = pd.concat([tables['view_average'],
                       tables['view_metric'].query("method in ['local_cov','global_cov']"),
                       tables['view_volume'].query("method in ['graph_scale','both_scale']")])
    if include_split:
        from view_split import ARMS, history
        more=pd.read_csv(HERE/'view_split_trials.csv')
        trial=pd.concat([trial,more[more.method.isin(ARMS[1:])]])
        paths.update({m:history for m in ARMS[1:]})
    records = []
    draws = {}
    cifar = None
    for b in BANKS:
        x,test,truth,e,y,_,_,_,_,ann = inputs(b)
        if b!='imagenet50':
            assert 'cifar100n' in y
            if cifar is None:
                cifar = truth.copy()
            np.testing.assert_array_equal(cifar,truth)
        ref = ref_frame(b).assign(bank=b)
        deployed = pd.read_csv(HERE/'consensus_trials.csv')
        for case in cases(b):
            def hits(seq, table, m):
                u=table[(table.method==m)&(table.bank==b)&(table.condition==case)&(table.budget<=1400)]
                assert len(u)==14 and u.annotation_sha256.eq(ann[case][1]).all()
                return correct(b,e,x,test,y[case],truth,seq,u.set_index('budget'))
            candidates = np.stack([hits(fn(b,m),trial,m) for m,fn in paths.items()])
            controls = [hits(original(b,case,m,e),ref,m) for m in ['maxherding','uherding','probcover']]
            controls.append(hits(published(b,case,e,y[case]),deployed,'published'))
            for stem in (['direction','direction_anchor'] if b=='imagenet50' else ['direction']):
                seq=np.load(HERE/f'{stem}_{b}.npz')['pc']
                controls.append(hits(seq,pd.read_csv(HERE/f'{stem}_raw.csv'),'pc'))
            controls=np.stack(controls)
            best=controls.mean(axis=2).max(axis=0)
            expected=base[(base.bank==b)&(base.condition==case)&(base.budget<=1400)].sort_values('budget')
            np.testing.assert_allclose(100*best,expected.originals,atol=1.e-6)
            changes=100*(candidates.mean(axis=2)-best)
            draw=resample(candidates,controls,truth,161209 if b!='imagenet50' else 161210)
            draws.setdefault(case,[]).append(draw)
            for m,d in zip(paths,changes):
                records.append(dict(bank=b,condition=case,method=m,wins=(d>0).sum(),gain=d.mean()))
            print(b,case,'verified',flush=True)
    results = []
    for case, matrices in draws.items():
        frame = pd.DataFrame([r for r in records if r['condition']==case])
        samples = np.column_stack(matrices)
        assert samples.shape==(DRAWS,len(frame))
        low,high,k = band(frame.gain.to_numpy(),samples)
        results.append(frame.assign(lower=low,upper=high,critical=k,count=len(frame),draws=DRAWS))
    out = pd.concat(results, ignore_index=True)
    assert len(out)==len(paths)*5
    if include_split:
        old=pd.read_csv(HERE/'view_family.csv')
        check=out.merge(old,on=['method','condition','bank'],validate='one_to_one')
        assert len(check)==35
        np.testing.assert_allclose(check.gain_x,check.gain_y,atol=1.e-6)
    dest='view_split_family.csv' if include_split else 'view_family.csv'
    out.to_csv(HERE/dest, index=False, float_format='%.7f')
    keep=['instantf',*list(paths)[-2:]]
    print(out.query("method in @keep and condition=='clean'").round(3).to_string(index=False))


if __name__=='__main__':
    evaluate()
